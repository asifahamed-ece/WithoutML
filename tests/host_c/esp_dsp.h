/* Host stand-in for ESP-DSP: same contract as the radix-2 complex FFT. */
#pragma once
#include <math.h>
#include <string.h>
typedef int esp_err_t;
#define ESP_OK 0
static inline esp_err_t dsps_fft2r_init_fc32(float *table, int size)
{
    (void)table; (void)size;
    return ESP_OK;
}
/* Writes bins in natural order, so the bit-reversal step is a no-op here. */
static inline esp_err_t dsps_fft2r_fc32(float *data, int n)
{
    static double re[512], im[512];
    for (int k = 0; k < n; k++) {
        re[k] = im[k] = 0.0;
        for (int i = 0; i < n; i++) {
            double a = -2.0 * 3.14159265358979323846 * (double)((k * i) % n) / n;
            re[k] += data[2 * i] * cos(a) - data[2 * i + 1] * sin(a);
            im[k] += data[2 * i] * sin(a) + data[2 * i + 1] * cos(a);
        }
    }
    for (int k = 0; k < n; k++) {
        data[2 * k] = (float)re[k];
        data[2 * k + 1] = (float)im[k];
    }
    return ESP_OK;
}
static inline esp_err_t dsps_bit_rev_fc32(float *data, int n)
{
    (void)data; (void)n;
    return ESP_OK;
}
