 Derived From: upstream repo `asifahamed-ece/RescuePulse`, pinned commit `4f580a6d646d8baa831073b49fee791f3e9b249f`
 Upstream paths copied to `firmware/`:
   - Rescue_Pulse_PIO/platformio.ini        -> firmware/platformio.ini
   - Rescue_Pulse_PIO/sdkconfig.defaults    -> firmware/sdkconfig.defaults
   - Rescue_Pulse_PIO/sdkconfig.edgehax_esp32s3_pro -> firmware/sdkconfig.edgehax_esp32s3_pro
   - Rescue_Pulse_PIO/src/main.c            -> firmware/src/main.c (upstream copy at firmware/src/main.c.upstream)
   - Rescue_Pulse_PIO/src/inference.cpp     -> firmware/src/inference.cpp
   - Rescue_Pulse_PIO/src/inference.h       -> firmware/src/inference.h
   - Rescue_Pulse_PIO/src/traffic_ctrl.c    -> firmware/src/traffic_ctrl.c
   - Rescue_Pulse_PIO/src/traffic_ctrl.h    -> firmware/src/traffic_ctrl.h
   - Rescue_Pulse_PIO/src/display_st7735s.c -> firmware/src/display_st7735s.c
   - Rescue_Pulse_PIO/src/display_st7735s.h -> firmware/src/display_st7735s.h
   - Rescue_Pulse_PIO/src/i2s_capture.c     -> firmware/src/i2s_capture.c
   - Rescue_Pulse_PIO/src/i2s_capture.h     -> firmware/src/i2s_capture.h
   - Rescue_Pulse_PIO/src/idf_component.yml -> firmware/src/idf_component.yml
   - Rescue_Pulse_PIO/src/mel_tables.h      -> firmware/src/mel_tables.h
   - Rescue_Pulse_PIO/src/mfcc.c            -> firmware/src/mfcc.c
   - Rescue_Pulse_PIO/src/mfcc.h            -> firmware/src/mfcc.h
   - Rescue_Pulse_PIO/src/model_config.h    -> firmware/src/model_config.h
   - Rescue_Pulse_PIO/src/model_data.cc     -> firmware/src/model_data.cc
   - Rescue_Pulse_PIO/src/test_vectors.h    -> firmware/src/test_vectors.h
   - Rescue_Pulse_PIO/CMakeLists.txt          -> firmware/CMakeLists.txt
   - Rescue_Pulse_PIO/partitions_16MB.csv     -> firmware/partitions_16MB.csv
   - Rescue_Pulse_PIO/.gitignore              -> firmware/.gitignore
   - Rescue_Pulse_PIO/include/README          -> firmware/include/README
   - Rescue_Pulse_PIO/lib/README              -> firmware/lib/README
   - Rescue_Pulse_PIO/test/README             -> firmware/test/README
 License: Apache-2.0 (see repo LICENSE)
 This tree is derived and must not be edited by hand except the files listed as intentionally modified:
   - src/main.c       (add CONFIG_RP_DETECTOR_ML / CONFIG_RP_DETECTOR_DSP switches)
   - platformio.ini   (add DSP envs and esp_dsp dependency)
   - src/mfcc.c       (16-byte align the FFT buffer; upstream's is unaligned, which breaks MFCC parity on the S3)
   - src/display_st7735s.c  (show SIREN / NO SIREN as the main text, label the DSP build correctly; wiring and driver unchanged)
   - firmware/src/siren_dsp.h  (new DSP header)
   - firmware/src/siren_dsp.c  (new DSP source)
   - firmware/src/siren_vote.h  (new, DSP block vote)
   - scripts/gen_dsp_params_header.py  (new)
   - tests/test_dsp_param_header.py  (new)
   - tests/test_firmware_selector.py  (new)