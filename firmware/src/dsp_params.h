/*
 * Auto-generated file. Do not edit by hand.
 * Generated from dsp_params.json (tuned_on: dev)
 * dev_f1: 0.9135004042037187  |  provenance: scripts/tune_dsp.py
 * manifest: corpus/manifests/benchmark_v1.jsonl
 * timestamp: 2026-12-20T13:23:10.436745+00:00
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
#define RP_DSP_HARM_REF 20.0f
#define RP_DSP_SNR_MIN_DB 20.0f
#define RP_DSP_SNR_REF_DB 40.0f
#define RP_DSP_PRE_EMPH 0.0f
#define RP_DSP_EMA_ALPHA 0.1f
#define RP_DSP_CONF_ON 0.65f
#define RP_DSP_CONF_OFF 0.35f
#define RP_DSP_SUSTAIN_ON_FRAMES 10
#define RP_DSP_SUSTAIN_OFF_FRAMES 8
#define RP_DSP_SPAN_WINDOW_FRAMES 50
#define RP_DSP_MIN_SPAN_HZ 160.0f
#define RP_DSP_SPAN_MIN_RAW_CONF 0.25f
#define RP_DSP_GATE_STEADY_TONES 1
