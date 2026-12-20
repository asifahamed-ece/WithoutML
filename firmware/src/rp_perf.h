/*
 * rp_perf.h - serial timing records for the ML vs DSP comparison
 * Part of WithoutML; Apache-2.0, see LICENSE. Only used with -DRP_PERF.
 *
 * Both detectors are timed over the same unit: one 16640-sample (1.04 s)
 * block, from PCM to decision score. Shared work (capture, RMS, TDOA,
 * display) is excluded. One line is printed per block, after the clock is
 * read. Parsed by scripts/parse_device_metrics.py:
 *
 *   RP_PERF boot  env=<ml|dsp> free_heap=.. min_free_heap=.. stack_main=..
 *                 reset_reason=.. cpu_mhz=..
 *   RP_PERF bench env=.. idx=.. kind=<ml|dsp>_block us=.. rms=.. score=.. decision=..
 *   RP_PERF block (same fields; live microphone audio)
 */
#pragma once

#include <stdio.h>

#include "esp_clk_tree.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#if defined(CONFIG_RP_DETECTOR_ML)
#define RP_PERF_ENV "ml"
#else
#define RP_PERF_ENV "dsp"
#endif

static inline void rp_perf_boot(void)
{
    uint32_t hz = 0;
    esp_clk_tree_src_get_freq_hz(SOC_MOD_CLK_CPU, ESP_CLK_TREE_SRC_FREQ_PRECISION_CACHED, &hz);
    printf("RP_PERF boot env=" RP_PERF_ENV " free_heap=%u min_free_heap=%u "
           "stack_main=%u reset_reason=%d cpu_mhz=%u\n",
           (unsigned)esp_get_free_heap_size(),
           (unsigned)esp_get_minimum_free_heap_size(),
           (unsigned)uxTaskGetStackHighWaterMark(NULL),
           (int)esp_reset_reason(), (unsigned)(hz / 1000000u));
}

static inline void rp_perf_record(const char *type, int idx, int us, float rms,
                                  float score, bool decision)
{
    printf("RP_PERF %s env=" RP_PERF_ENV " idx=%d kind=" RP_PERF_ENV "_block us=%d "
           "rms=%.4f score=%.4f decision=%d\n",
           type, idx, us, (double)rms, (double)score, decision ? 1 : 0);
}
