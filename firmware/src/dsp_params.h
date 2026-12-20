/*
 * Auto-generated file. Do not edit by hand.
 * Generated from dsp_params.json (tuned_on: dev)
 * dev_f1: 0.7981366459627329  |  provenance: scripts/tune_dsp.py
 * manifest: corpus/manifests/benchmark_v1.jsonl, corpus/manifests/esc50_dev.jsonl
 * timestamp: 2026-12-20T13:55:02.626830+00:00
 * Regenerate with: python scripts/gen_dsp_params_header.py
 */

#pragma once

#define RP_DSP_SAMPLE_RATE 16000
#define RP_DSP_FRAME_SIZE 512
#define RP_DSP_HOP_SIZE 160
#define RP_DSP_RMS_MIN 0.02f
#define RP_DSP_BAND_LOW_HZ 300.0f
#define RP_DSP_BAND_HIGH_HZ 4000.0f
#define RP_DSP_F0_MIN_HZ 300.0f
#define RP_DSP_F0_MAX_HZ 1800.0f
#define RP_DSP_HARMONICS 4
#define RP_DSP_HARM_REF 16.0f
#define RP_DSP_SNR_MIN_DB 20.0f
#define RP_DSP_SNR_REF_DB 40.0f
#define RP_DSP_PRE_EMPH 0.0f
#define RP_DSP_EMA_ALPHA 0.1f
#define RP_DSP_CONF_ON 0.65f
#define RP_DSP_CONF_OFF 0.35f
#define RP_DSP_SUSTAIN_ON_FRAMES 10
#define RP_DSP_SUSTAIN_OFF_FRAMES 8
#define RP_DSP_TRACK_KEEP_RATIO 0.4f
#define RP_DSP_TRACK_MAX_STEP_BINS 1
#define RP_DSP_TRACK_MAX_GAP_FRAMES 3
#define RP_DSP_MIN_GLIDE_HZ 125.0f
#define RP_DSP_GLIDE_HOLD_FRAMES 100
#define RP_DSP_GLIDE_MIN_RAW_CONF 0.3f
#define RP_DSP_GATE_STEADY_TONES 1
