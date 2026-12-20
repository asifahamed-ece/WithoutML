/*
 * siren_dsp.c - hand-written non-ML DSP siren detector for ESP32-S3
 * Derived from the RescuePulse ESP32-S3 audio pipeline (Apache-2.0).
 *
 * Port of the host reference in src/withoutml/dsp_detector.py:
 *
 *   frame (512 samples, periodic Hann) -> rFFT -> |X|^2 PSD ->
 *     band_ratio (non-DC power in [band_low_hz, band_high_hz])
 *     noise_floor = median of the bins inside that band
 *     harmonic comb over candidate f0 bins in [f0_min_hz, f0_max_hz]:
 *         sum_h peak(h*f0) - peak((h+0.5)*f0), normalised by
 *         harmonics * mean_psd, where peak(b) = max(psd[b-1..b+1])
 *     snr = 10*log10(strongest band bin / noise_floor)
 *     raw_conf = 0.5*clip(harm/harm_ref)
 *                + 0.3*clip((snr-snr_min_db)/(snr_ref_db-snr_min_db))
 *                + 0.2*clip((band_ratio-0.35)/0.20); 0 if rms < rms_min
 *   temporal: quiet reset, EMA, pitch-glide gate (GlideGate), hysteresis, sustain counters -- identical rules to
 *     run_state_machine() in dsp_detector.py.
 *
 * No heap allocation: all buffers are static and aligned for ESP-DSP.
 * FFT: dsps_fft2r_fc32 on a real-input trick is NOT used; a plain
 * 512-point complex FFT of the windowed real frame gives the same
 * half-spectrum (bins 0..256) as numpy.rfft.
 */

#include "siren_dsp.h"

#include <math.h>
#include <string.h>

#include "esp_dsp.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"

static const char *TAG = "siren_dsp";

#define DSP_PI 3.14159265358979323846f

/* ------------------------------------------------------------------ */
/*  Static buffers (no heap)                                          */
/* ------------------------------------------------------------------ */

/* 512 complex samples -> 1024 floats, 16-byte aligned for ESP-DSP. */
#define DSP_MAX_FRAME 512
#define DSP_MAX_HARMONICS 8

static float s_fft_buf[2 * DSP_MAX_FRAME] __attribute__((aligned(16)));
static float s_window[DSP_MAX_FRAME] __attribute__((aligned(16)));
static float s_psd[DSP_MAX_FRAME / 2 + 1] __attribute__((aligned(16)));
static float s_peak[DSP_MAX_FRAME / 2 + 1] __attribute__((aligned(16)));
/* Comb score per F0 candidate bin; entry 0 is the lowest candidate. */
static float s_comb[DSP_MAX_FRAME / 2 + 1];
static float s_sort_tmp[DSP_MAX_FRAME / 2 + 1] __attribute__((aligned(16)));

/* Rolling state */
typedef struct {
    bool initialized;
    bool fft_ready;
    siren_dsp_config_t cfg;

    bool state_on;
    bool ema_valid;
    float ema;
    int on_count;
    int off_count;

    /* Glide gate; positions index s_comb, -1 means no track. */
    int track;
    int track_gap;
    int track_low;
    int track_high;
    int glide_hold;

    int frame_idx;
    int pending_frames_emitted;
} siren_dsp_state_t;

static siren_dsp_state_t s_state;
static int s_window_len = 0;

/* RP_PERF accumulation */
static int s_perf_frames = 0;
static int64_t s_perf_total_us = 0;
static int64_t s_perf_max_us = 0;

/* ------------------------------------------------------------------ */
/*  Helpers                                                           */
/* ------------------------------------------------------------------ */

static inline float clipf(float x, float lo, float hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static void build_periodic_hann(int n)
{
    for (int i = 0; i < n; i++) {
        /* w[i] = 0.5 - 0.5*cos(2*pi*i/n): periodic, N denominator */
        s_window[i] = 0.5f - 0.5f * cosf(2.0f * DSP_PI * (float)i / (float)n);
    }
    s_window_len = n;
}

static void glide_reset(void)
{
    s_state.track = -1;
    s_state.track_gap = 0;
    s_state.track_low = 0;
    s_state.track_high = 0;
    s_state.glide_hold = 0;
}

static void reset_state(void)
{
    s_state.state_on = false;
    s_state.ema_valid = false;
    s_state.ema = 0.0f;
    s_state.on_count = 0;
    s_state.off_count = 0;
    glide_reset();
    s_state.frame_idx = 0;
    s_perf_frames = 0;
    s_perf_total_us = 0;
    s_perf_max_us = 0;
}

static void copy_cfg(siren_dsp_config_t *dst, const siren_dsp_config_t *src)
{
    dst->sample_rate = src->sample_rate;
    dst->frame_size = src->frame_size;
    dst->hop_size = src->hop_size;
    dst->rms_min = src->rms_min;
    dst->band_low_hz = src->band_low_hz;
    dst->band_high_hz = src->band_high_hz;
    dst->f0_min_hz = src->f0_min_hz;
    dst->f0_max_hz = src->f0_max_hz;
    dst->harmonics = src->harmonics;
    dst->harm_ref = src->harm_ref;
    dst->snr_min_db = src->snr_min_db;
    dst->snr_ref_db = src->snr_ref_db;
    dst->ema_alpha = src->ema_alpha;
    dst->conf_on = src->conf_on;
    dst->conf_off = src->conf_off;
    dst->sustain_on_frames = src->sustain_on_frames;
    dst->sustain_off_frames = src->sustain_off_frames;
    dst->track_keep_ratio = src->track_keep_ratio;
    dst->track_max_step_bins = src->track_max_step_bins;
    dst->track_max_gap_frames = src->track_max_gap_frames;
    dst->min_glide_hz = src->min_glide_hz;
    dst->glide_hold_frames = src->glide_hold_frames;
    dst->glide_min_raw_conf = src->glide_min_raw_conf;
    dst->gate_steady_tones = src->gate_steady_tones;
}

static void default_cfg(siren_dsp_config_t *cfg)
{
    cfg->sample_rate = RP_DSP_SAMPLE_RATE;
    cfg->frame_size = RP_DSP_FRAME_SIZE;
    cfg->hop_size = RP_DSP_HOP_SIZE;
    cfg->rms_min = RP_DSP_RMS_MIN;
    cfg->band_low_hz = RP_DSP_BAND_LOW_HZ;
    cfg->band_high_hz = RP_DSP_BAND_HIGH_HZ;
    cfg->f0_min_hz = RP_DSP_F0_MIN_HZ;
    cfg->f0_max_hz = RP_DSP_F0_MAX_HZ;
    cfg->harmonics = RP_DSP_HARMONICS;
    cfg->harm_ref = RP_DSP_HARM_REF;
    cfg->snr_min_db = RP_DSP_SNR_MIN_DB;
    cfg->snr_ref_db = RP_DSP_SNR_REF_DB;
    cfg->ema_alpha = RP_DSP_EMA_ALPHA;
    cfg->conf_on = RP_DSP_CONF_ON;
    cfg->conf_off = RP_DSP_CONF_OFF;
    cfg->sustain_on_frames = RP_DSP_SUSTAIN_ON_FRAMES;
    cfg->sustain_off_frames = RP_DSP_SUSTAIN_OFF_FRAMES;
    cfg->track_keep_ratio = RP_DSP_TRACK_KEEP_RATIO;
    cfg->track_max_step_bins = RP_DSP_TRACK_MAX_STEP_BINS;
    cfg->track_max_gap_frames = RP_DSP_TRACK_MAX_GAP_FRAMES;
    cfg->min_glide_hz = RP_DSP_MIN_GLIDE_HZ;
    cfg->glide_hold_frames = RP_DSP_GLIDE_HOLD_FRAMES;
    cfg->glide_min_raw_conf = RP_DSP_GLIDE_MIN_RAW_CONF;
    cfg->gate_steady_tones = RP_DSP_GATE_STEADY_TONES;
}

/* ------------------------------------------------------------------ */
/*  Per-frame feature extraction                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    float rms;
    float band_ratio;
    float noise_floor;
    float snr;
    float harmonic_score;
    float f0_hz;
    float raw_conf;
    float peak_hz;
    int best_pos;   /* index of f0_hz in s_comb */
    int num_pos;    /* valid entries in s_comb */
} frame_features_t;

static void extract_frame_features(const float *frame, int n,
                                   const siren_dsp_config_t *cfg,
                                   frame_features_t *out)
{
    const int half = n / 2;

    /* RMS over raw (unwindowed) PCM in [-1, 1]. */
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += frame[i] * frame[i];
    }
    float rms = sqrtf(acc / (float)n);

    /* Window into the complex FFT buffer: real part = x*w, imag = 0. */
    for (int i = 0; i < n; i++) {
        s_fft_buf[2 * i] = frame[i] * s_window[i];
        s_fft_buf[2 * i + 1] = 0.0f;
    }

    int64_t t_fft0 = esp_timer_get_time();
    dsps_fft2r_fc32(s_fft_buf, n);
    dsps_bit_rev_fc32(s_fft_buf, n);
    /* One real-input FFT: the result is already the full complex
     * spectrum in s_fft_buf[2*i], s_fft_buf[2*i+1] for bins 0..n-1. */
    int64_t t_fft1 = esp_timer_get_time();

    /* Power spectral density |X[k]|^2 for bins 0..n/2. */
    for (int k = 0; k <= half; k++) {
        float re = s_fft_buf[2 * k];
        float im = s_fft_buf[2 * k + 1];
        s_psd[k] = re * re + im * im;
    }

    const float bin_hz = (float)cfg->sample_rate / (float)n;

    /* Total non-DC power and band ratio. */
    float total_power = 0.0f;
    for (int k = 1; k <= half; k++) {
        total_power += s_psd[k];
    }
    float band_power = 0.0f;
    float band_max = 0.0f;
    int m = 0; /* bins inside the siren band, copied for the median */
    for (int k = 1; k <= half; k++) {
        float f = (float)k * bin_hz;
        if (f >= cfg->band_low_hz && f <= cfg->band_high_hz) {
            band_power += s_psd[k];
            if (s_psd[k] > band_max) band_max = s_psd[k];
            s_sort_tmp[m++] = s_psd[k];
        }
    }
    out->band_ratio = (total_power > 0.0f) ? (band_power / total_power) : 0.0f;
    const float mean_psd = total_power / (float)half;

    /* Noise floor: median band bin. Insertion sort, m is ~119 by default. */
    for (int i = 1; i < m; i++) {
        float v = s_sort_tmp[i];
        int j = i - 1;
        while (j >= 0 && s_sort_tmp[j] > v) {
            s_sort_tmp[j + 1] = s_sort_tmp[j];
            j--;
        }
        s_sort_tmp[j + 1] = v;
    }
    float noise_floor = 0.0f;
    if (m > 0) {
        noise_floor = 0.5f * (s_sort_tmp[(m - 1) / 2] + s_sort_tmp[m / 2]);
    }
    out->noise_floor = noise_floor;

    /* peak(b) = max(psd[b-1], psd[b], psd[b+1]) with edge clamping. */
    for (int k = 0; k <= half; k++) {
        float a = s_psd[(k > 0) ? k - 1 : 0];
        float b = s_psd[k];
        float c = s_psd[(k < half) ? k + 1 : half];
        float p = a > b ? a : b;
        s_peak[k] = p > c ? p : c;
    }

    /* Candidate f0 bins in [f0_min_hz, f0_max_hz]. */
    int k_min = (int)ceilf(cfg->f0_min_hz / bin_hz);
    int k_max = (int)floorf(cfg->f0_max_hz / bin_hz);
    if (k_min < 1) k_min = 1;
    if (k_max > half) k_max = half;

    int harmonics = cfg->harmonics;
    if (harmonics < 1) harmonics = 1;
    if (harmonics > DSP_MAX_HARMONICS) harmonics = DSP_MAX_HARMONICS;
    float denom = (float)harmonics * mean_psd;

    int best_bin = k_min;
    float best_score = -1e30f;
    if (k_max >= k_min) {
        for (int k = k_min; k <= k_max; k++) {
            float score = 0.0f;
            if (denom > 0.0f && isfinite(denom)) {
                for (int h = 1; h <= harmonics; h++) {
                    int hi_idx = h * k;
                    /* lrintf rounds half to even, like numpy.rint. */
                    int lo_idx = (int)lrintf(((float)h + 0.5f) * (float)k);
                    if (hi_idx < 0) hi_idx = 0;
                    if (hi_idx > half) hi_idx = half;
                    if (lo_idx < 0) lo_idx = 0;
                    if (lo_idx > half) lo_idx = half;
                    score += s_peak[hi_idx] - s_peak[lo_idx];
                }
                score /= denom;
            }
            s_comb[k - k_min] = score;
            if (score > best_score) {
                best_score = score;
                best_bin = k;
            }
        }
    } else {
        best_score = 0.0f;
        best_bin = 1;
    }

    out->harmonic_score = isfinite(best_score) ? best_score : 0.0f;
    out->f0_hz = (float)best_bin * bin_hz;
    out->best_pos = (k_max >= k_min) ? best_bin - k_min : 0;
    out->num_pos = (k_max >= k_min) ? k_max - k_min + 1 : 0;

    int peak_arg = 1;
    float peak_max = s_psd[1];
    for (int k = 2; k <= half; k++) {
        if (s_psd[k] > peak_max) {
            peak_max = s_psd[k];
            peak_arg = k;
        }
    }
    out->peak_hz = (float)peak_arg * bin_hz;

    float snr = (noise_floor > 0.0f) ? 10.0f * log10f(band_max / noise_floor) : 0.0f;
    if (!isfinite(snr)) snr = 0.0f;
    out->snr = snr;

    float harm_term = (cfg->harm_ref > 0.0f)
        ? clipf(out->harmonic_score / cfg->harm_ref, 0.0f, 1.0f) : 0.0f;
    float snr_span = cfg->snr_ref_db - cfg->snr_min_db;
    float snr_term = (snr_span > 0.0f)
        ? clipf((snr - cfg->snr_min_db) / snr_span, 0.0f, 1.0f) : 0.0f;
    float band_term = clipf((out->band_ratio - 0.35f) / 0.20f, 0.0f, 1.0f);
    float raw_conf = 0.5f * harm_term + 0.3f * snr_term + 0.2f * band_term;
    if (rms < cfg->rms_min) raw_conf = 0.0f;
    out->rms = rms;
    out->raw_conf = clipf(raw_conf, 0.0f, 1.0f);

    (void)t_fft0;
    (void)t_fft1;
}

/* ------------------------------------------------------------------ */
/*  Temporal state machine (mirrors run_state_machine)                */
/* ------------------------------------------------------------------ */

static void glide_start(int position)
{
    s_state.track = position;
    s_state.track_low = position;
    s_state.track_high = position;
    s_state.track_gap = 0;
}

/* Mirrors GlideGate.update(): true while the pitch recently glided. */
static bool glide_gate_update(const frame_features_t *feat,
                              const siren_dsp_config_t *cfg)
{
    const bool strong = feat->raw_conf >= cfg->glide_min_raw_conf;
    int position = -1;
    if (strong && s_state.track >= 0) {
        int lo = s_state.track - cfg->track_max_step_bins;
        int hi = s_state.track + cfg->track_max_step_bins;
        if (lo < 0) lo = 0;
        if (hi > feat->num_pos - 1) hi = feat->num_pos - 1;
        int near = lo;
        for (int i = lo + 1; i <= hi; i++) {
            if (s_comb[i] > s_comb[near]) near = i;
        }
        if (s_comb[near] >= cfg->track_keep_ratio * feat->harmonic_score) {
            position = near;
        }
    }

    if (position >= 0) {
        s_state.track = position;
        s_state.track_gap = 0;
        if (position < s_state.track_low) s_state.track_low = position;
        if (position > s_state.track_high) s_state.track_high = position;
        float bin_hz = (float)cfg->sample_rate / (float)cfg->frame_size;
        float moved = (float)(s_state.track_high - s_state.track_low) * bin_hz;
        if (moved >= cfg->min_glide_hz) {
            s_state.glide_hold = cfg->glide_hold_frames;
            glide_start(position);
        }
    } else {
        s_state.track_gap++;
        if (s_state.track < 0 || s_state.track_gap > cfg->track_max_gap_frames) {
            s_state.track = -1;
            if (strong) glide_start(feat->best_pos);
        }
    }

    if (s_state.glide_hold > 0) {
        s_state.glide_hold--;
        return true;
    }
    return false;
}

static bool state_machine_step(const frame_features_t *feat,
                               const siren_dsp_config_t *cfg)
{
    /* Rule 1: quiet reset. */
    if (feat->raw_conf <= 0.0f) {
        s_state.state_on = false;
        s_state.on_count = 0;
        s_state.off_count = 0;
        s_state.ema_valid = true; /* smooth up from zero, as on the host */
        s_state.ema = 0.0f;
        glide_reset();
        return false;
    }

    /* Rule 2: EMA. */
    if (!s_state.ema_valid) {
        s_state.ema = feat->raw_conf;
        s_state.ema_valid = true;
    } else {
        s_state.ema = cfg->ema_alpha * feat->raw_conf
                    + (1.0f - cfg->ema_alpha) * s_state.ema;
    }

    /* Rule 3: glide gate. */
    bool gate_enabled = (cfg->gate_steady_tones != 0) && (cfg->min_glide_hz > 0.0f);
    bool gate_open = gate_enabled ? glide_gate_update(feat, cfg) : true;

    /* Rule 4: hysteresis + sustain. */
    if (!s_state.state_on) {
        if (gate_open && s_state.ema >= cfg->conf_on) {
            s_state.on_count++;
            if (s_state.on_count >= cfg->sustain_on_frames) {
                s_state.state_on = true;
                s_state.off_count = 0;
                return true;
            }
        } else {
            s_state.on_count = 0;
        }
        return false;
    }

    /* ON state */
    if (!gate_open || s_state.ema < cfg->conf_off) {
        s_state.off_count++;
        if (s_state.off_count >= cfg->sustain_off_frames) {
            s_state.state_on = false;
            s_state.on_count = 0;
            return false;
        }
        return true; /* still ON until the off sustain completes */
    }
    s_state.off_count = 0;
    return true;
}

/* ------------------------------------------------------------------ */
/*  Public API                                                        */
/* ------------------------------------------------------------------ */

void siren_dsp_init(const siren_dsp_config_t *cfg)
{
    memset(&s_state, 0, sizeof(s_state));
    if (cfg != NULL) {
        copy_cfg(&s_state.cfg, cfg);
    } else {
        default_cfg(&s_state.cfg);
    }

    if (s_state.cfg.frame_size <= 0 || s_state.cfg.frame_size > DSP_MAX_FRAME ||
        (s_state.cfg.frame_size & (s_state.cfg.frame_size - 1)) != 0) {
        ESP_LOGE(TAG, "invalid frame_size %d (need power of two <= %d)",
                 s_state.cfg.frame_size, DSP_MAX_FRAME);
        s_state.cfg.frame_size = DSP_MAX_FRAME;
    }
    if (s_state.cfg.hop_size <= 0) {
        s_state.cfg.hop_size = s_state.cfg.frame_size / 4;
    }

    if (s_window_len != s_state.cfg.frame_size) {
        build_periodic_hann(s_state.cfg.frame_size);
    }

    esp_err_t err = dsps_fft2r_init_fc32(NULL,
                                         s_state.cfg.frame_size > 64
                                             ? s_state.cfg.frame_size : 64);
    s_state.fft_ready = (err == ESP_OK);
    if (!s_state.fft_ready) {
        ESP_LOGE(TAG, "dsps_fft2r_init_fc32 failed: %d", (int)err);
    }

    reset_state();
    s_state.initialized = true;
    ESP_LOGI(TAG,
             "init: sr=%d frame=%d hop=%d harm=%d ema=%.2f on=%.2f/%.2f "
             "sustain=%d/%d glide=%.0fHz",
             s_state.cfg.sample_rate, s_state.cfg.frame_size, s_state.cfg.hop_size,
             s_state.cfg.harmonics, (double)s_state.cfg.ema_alpha,
             (double)s_state.cfg.conf_on, (double)s_state.cfg.conf_off,
             s_state.cfg.sustain_on_frames, s_state.cfg.sustain_off_frames,
             (double)s_state.cfg.min_glide_hz);
}

void siren_dsp_reset(void)
{
    reset_state();
}

int siren_dsp_frame_size(void)
{
    return s_state.initialized ? s_state.cfg.frame_size : RP_DSP_FRAME_SIZE;
}

int siren_dsp_hop_size(void)
{
    return s_state.initialized ? s_state.cfg.hop_size : RP_DSP_HOP_SIZE;
}

bool siren_dsp_process(const int16_t *pcm, int n,
                       float *out_score, float *out_f0_hz, int *out_frames)
{
    if (out_score != NULL) *out_score = 0.0f;
    if (out_f0_hz != NULL) *out_f0_hz = 0.0f;
    if (out_frames != NULL) *out_frames = 0;

    if (!s_state.initialized || !s_state.fft_ready) {
        return false;
    }
    if (pcm == NULL || n < s_state.cfg.frame_size) {
        return false;
    }

    const int frame_size = s_state.cfg.frame_size;
    const int hop = s_state.cfg.hop_size;
    static float s_frame[DSP_MAX_FRAME] __attribute__((aligned(16)));
    const float scale = 1.0f / 32768.0f;

    bool any_on = false;
    int frames = 0;
    int last_start = n - frame_size;
    for (int start = 0; start <= last_start; start += hop) {
        for (int i = 0; i < frame_size; i++) {
            s_frame[i] = (float)pcm[start + i] * scale;
        }

        frame_features_t feat;
        int64_t t0 = esp_timer_get_time();
        extract_frame_features(s_frame, frame_size, &s_state.cfg, &feat);
        bool on = state_machine_step(&feat, &s_state.cfg);
        int64_t t1 = esp_timer_get_time();
        int us = (int)(t1 - t0);

        if (on) any_on = true;
        frames++;
        s_perf_frames++;
        s_perf_total_us += (t1 - t0);
        if ((t1 - t0) > s_perf_max_us) s_perf_max_us = (t1 - t0);

        RP_PERF_BLOCK(s_state.frame_idx, us, feat.rms, feat.raw_conf, on ? 1 : 0);
        s_state.frame_idx++;

        if (out_score != NULL) *out_score = feat.raw_conf;
        if (out_f0_hz != NULL) *out_f0_hz = feat.f0_hz;
    }

    if (out_frames != NULL) *out_frames = frames;
    return any_on;
}
