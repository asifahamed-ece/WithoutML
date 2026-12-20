/*
 * siren_dsp.h - hand-written DSP siren detector for ESP32-S3
 *
 * Part of the WithoutML experiment: the same ESP32-S3 capture / DoA /
 * traffic pipeline as RescuePulse, with the INT8 CNN decision block
 * replaced by a non-ML spectral detector.  Apache-2.0; see LICENSE.
 *
 * The maths mirrors the host reference implementation in
 * src/withoutml/dsp_detector.py exactly (periodic Hann, 512-pt rFFT,
 * PSD power, in-band median noise floor, harmonic comb with valley
 * subtraction, EMA + pitch-glide gate + hysteresis + sustain).  Keep the
 * two in sync; tests/test_firmware_dsp_parity.py compiles siren_dsp.c on
 * the host and compares it with Python frame by frame.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

/* ------------------------------------------------------------------ */
/*  Configuration (mirrors the host DspConfig fields that matter)      */
/* ------------------------------------------------------------------ */
typedef struct {
    int   sample_rate;          /* Hz, must be 16000 */
    int   frame_size;           /* FFT size in samples (512) */
    int   hop_size;             /* samples between frames (160) */

    float rms_min;              /* RMS gate; below this raw_conf is 0 */
    float band_low_hz;          /* siren band lower edge */
    float band_high_hz;         /* siren band upper edge */
    float f0_min_hz;            /* F0 search lower bound */
    float f0_max_hz;            /* F0 search upper bound */

    int   harmonics;            /* comb harmonics examined */
    float harm_ref;             /* harmonic score at full confidence */
    float snr_min_db;           /* in-band peak/floor giving zero confidence */
    float snr_ref_db;           /* in-band peak/floor at full confidence */

    float ema_alpha;            /* EMA smoothing factor (0 < a <= 1) */
    float conf_on;              /* EMA threshold to count as ON */
    float conf_off;             /* EMA threshold to count as OFF */
    int   sustain_on_frames;    /* consecutive ON frames to latch ON */
    int   sustain_off_frames;   /* consecutive OFF frames to drop to IDLE */

    float track_keep_ratio;     /* keep the track at this share of the best score */
    int   track_max_step_bins;  /* largest pitch change per frame, in FFT bins */
    int   track_max_gap_frames; /* frames a track survives without support */
    float min_glide_hz;         /* smooth movement that opens the gate (0 = off) */
    int   glide_hold_frames;    /* frames the gate stays open after a glide */
    float glide_min_raw_conf;   /* min raw_conf for a frame to extend a track */
    int   gate_steady_tones;    /* 1 = require F0 modulation */
} siren_dsp_config_t;

/* ------------------------------------------------------------------ */
/*  Compiled-in defaults                                               */
/* ------------------------------------------------------------------ */
/* These are overridden by firmware/src/dsp_params.h, which is
 * generated from the frozen configs/dsp_params.json by
 * scripts/gen_dsp_params_header.py.  Never hand-edit the generated
 * header; regenerate it. */
#include "dsp_params.h"

#ifndef RP_DSP_SAMPLE_RATE
#define RP_DSP_SAMPLE_RATE            16000
#endif
#ifndef RP_DSP_FRAME_SIZE
#define RP_DSP_FRAME_SIZE               512
#endif
#ifndef RP_DSP_HOP_SIZE
#define RP_DSP_HOP_SIZE                 160
#endif
#ifndef RP_DSP_RMS_MIN
#define RP_DSP_RMS_MIN                 0.02f
#endif
#ifndef RP_DSP_BAND_LOW_HZ
#define RP_DSP_BAND_LOW_HZ            300.0f
#endif
#ifndef RP_DSP_BAND_HIGH_HZ
#define RP_DSP_BAND_HIGH_HZ          4000.0f
#endif
#ifndef RP_DSP_F0_MIN_HZ
#define RP_DSP_F0_MIN_HZ              300.0f
#endif
#ifndef RP_DSP_F0_MAX_HZ
#define RP_DSP_F0_MAX_HZ             1800.0f
#endif
#ifndef RP_DSP_HARMONICS
#define RP_DSP_HARMONICS                  4
#endif
#ifndef RP_DSP_HARM_REF
#define RP_DSP_HARM_REF               16.0f
#endif
#ifndef RP_DSP_SNR_MIN_DB
#define RP_DSP_SNR_MIN_DB             20.0f
#endif
#ifndef RP_DSP_SNR_REF_DB
#define RP_DSP_SNR_REF_DB             40.0f
#endif
#ifndef RP_DSP_EMA_ALPHA
#define RP_DSP_EMA_ALPHA              0.35f
#endif
#ifndef RP_DSP_CONF_ON
#define RP_DSP_CONF_ON                0.55f
#endif
#ifndef RP_DSP_CONF_OFF
#define RP_DSP_CONF_OFF               0.35f
#endif
#ifndef RP_DSP_SUSTAIN_ON_FRAMES
#define RP_DSP_SUSTAIN_ON_FRAMES          3
#endif
#ifndef RP_DSP_SUSTAIN_OFF_FRAMES
#define RP_DSP_SUSTAIN_OFF_FRAMES         8
#endif
#ifndef RP_DSP_TRACK_KEEP_RATIO
#define RP_DSP_TRACK_KEEP_RATIO             0.4f
#endif
#ifndef RP_DSP_TRACK_MAX_STEP_BINS
#define RP_DSP_TRACK_MAX_STEP_BINS             1
#endif
#ifndef RP_DSP_TRACK_MAX_GAP_FRAMES
#define RP_DSP_TRACK_MAX_GAP_FRAMES            3
#endif
#ifndef RP_DSP_MIN_GLIDE_HZ
#define RP_DSP_MIN_GLIDE_HZ               125.0f
#endif
#ifndef RP_DSP_GLIDE_HOLD_FRAMES
#define RP_DSP_GLIDE_HOLD_FRAMES              50
#endif
#ifndef RP_DSP_GLIDE_MIN_RAW_CONF
#define RP_DSP_GLIDE_MIN_RAW_CONF           0.3f
#endif
#ifndef RP_DSP_GATE_STEADY_TONES
#define RP_DSP_GATE_STEADY_TONES          1
#endif

/* ------------------------------------------------------------------ */
/*  API                                                               */
/* ------------------------------------------------------------------ */

/* Initialise the detector.  ``cfg`` may be NULL to use the compiled-in
 * defaults above.  Allocates nothing: every buffer is static. */
void siren_dsp_init(const siren_dsp_config_t *cfg);

/* Process one block of mono int16 PCM.
 *
 * The block is framed internally at ``cfg.hop_size`` with
 * ``cfg.frame_size`` samples per frame (10 ms hop / 32 ms frame at
 * 16 kHz), and the temporal state machine runs per frame.  The block
 * decision is true when any frame inside it latched ON.
 *
 * ``out_score``  last frame's raw confidence (0..1), may be NULL
 * ``out_f0_hz``  last frame's F0 estimate in Hz, may be NULL
 * ``out_frames`` frames processed, may be NULL
 *
 * Returns true when the detector is ON at the end of the block.
 * The caller owns the pointers. */
bool siren_dsp_process(const int16_t *pcm, int n,
                       float *out_score, float *out_f0_hz, int *out_frames);

/* Clear EMA, counters and the pitch track. */
void siren_dsp_reset(void);

/* Frame size / hop used by the detector. */
int siren_dsp_frame_size(void);
int siren_dsp_hop_size(void);

/* ------------------------------------------------------------------ */
/*  RP_PERF instrumentation (enabled with -DRP_PERF)                  */
/* ------------------------------------------------------------------ */
/* Emits one line per processed frame, parsed by
 * scripts/parse_device_metrics.py:
 *
 *   RP_PERF block env=dsp idx=<n> kind=dsp_frame us=<int> rms=<f> score=<f> decision=<0|1>
 *   RP_PERF fft   env=dsp idx=<n> us=<int>
 *   RP_PERF done  env=dsp blocks=<n> mean_us=<f> p95_us=<f> max_us=<f>
 */
#ifdef RP_PERF
#include <stdio.h>

#define RP_PERF_BLOCK(idx, us, rms, score, decision)                          \
    do {                                                                      \
        printf("RP_PERF block env=dsp idx=%d kind=dsp_frame us=%d "           \
               "rms=%.6f score=%.6f decision=%d\n",                           \
               (int)(idx), (int)(us), (double)(rms), (double)(score),         \
               (int)(decision));                                              \
    } while (0)

#define RP_PERF_FFT(idx, us)                                                  \
    do {                                                                      \
        printf("RP_PERF fft env=dsp idx=%d us=%d\n", (int)(idx), (int)(us));  \
    } while (0)

#define RP_PERF_DONE(blocks, mean_us, p95_us, max_us)                         \
    do {                                                                      \
        printf("RP_PERF done env=dsp blocks=%d mean_us=%.2f p95_us=%.2f "     \
               "max_us=%.2f\n",                                               \
               (int)(blocks), (double)(mean_us), (double)(p95_us),            \
               (double)(max_us));                                             \
    } while (0)

#else /* !RP_PERF */

#define RP_PERF_BLOCK(idx, us, rms, score, decision)                          \
    do {                                                                      \
        (void)(idx); (void)(us); (void)(rms); (void)(score); (void)(decision); \
    } while (0)

#define RP_PERF_FFT(idx, us)                                                  \
    do {                                                                      \
        (void)(idx); (void)(us);                                              \
    } while (0)

#define RP_PERF_DONE(blocks, mean_us, p95_us, max_us)                         \
    do {                                                                      \
        (void)(blocks); (void)(mean_us); (void)(p95_us); (void)(max_us);      \
    } while (0)

#endif /* RP_PERF */
