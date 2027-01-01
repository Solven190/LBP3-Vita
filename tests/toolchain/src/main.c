// Toolchain test app for the LBP3 Vita port, phase 0.
// Original code written for this project: draws a clear scene with
// libvita2d, polls input, and writes a log plus a marker file so a
// headless emulator run leaves verifiable evidence.

#include <psp2/ctrl.h>
#include <psp2/io/fcntl.h>
#include <psp2/kernel/processmgr.h>
#include <vita2d.h>

#include <stdio.h>
#include <string.h>

#define LOG_PATH "ux0:data/lbpt-test.log"
#define MARKER_PATH "ux0:data/lbpt-test.ok"
#define RUN_FRAMES 600

static void log_line(const char *text) {
    FILE *f = fopen(LOG_PATH, "a");
    if (f) {
        fprintf(f, "%s\n", text);
        fclose(f);
    }
}

int main(void) {
    remove(LOG_PATH);
    remove(MARKER_PATH);
    log_line("lbpt-test: start");

    vita2d_init();
    vita2d_set_clear_color(RGBA8(24, 32, 64, 255));
    vita2d_pgf *font = vita2d_load_default_pgf();
    log_line(font ? "lbpt-test: vita2d ready, font loaded"
                  : "lbpt-test: vita2d ready, no font");

    sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG);

    int frames = 0;
    int saw_input = 0;
    while (frames < RUN_FRAMES) {
        SceCtrlData pad;
        memset(&pad, 0, sizeof(pad));
        if (sceCtrlPeekBufferPositive(0, &pad, 1) > 0 && pad.buttons != 0) {
            saw_input = 1;
        }

        vita2d_start_drawing();
        vita2d_clear_screen();

        // Backdrop bands and a moving block: unambiguous in a screenshot.
        vita2d_draw_rectangle(0, 0, 960, 120, RGBA8(46, 84, 160, 255));
        vita2d_draw_rectangle(0, 424, 960, 120, RGBA8(32, 120, 84, 255));
        float x = 80.0f + (float)(frames % 480);
        vita2d_draw_rectangle(x, 220, 160, 110, RGBA8(240, 180, 48, 255));
        vita2d_draw_rectangle(x + 20, 240, 120, 70, RGBA8(200, 72, 72, 255));
        vita2d_draw_fill_circle(800, 272, 64, RGBA8(240, 240, 240, 255));
        vita2d_draw_fill_circle(800, 272, 40, RGBA8(24, 32, 64, 255));

        if (font) {
            vita2d_pgf_draw_text(font, 48, 72, RGBA8(255, 255, 255, 255),
                                 1.6f, "LBP3 VITA TOOLCHAIN TEST");
            char line[96];
            snprintf(line, sizeof(line), "frame %d / %d   input: %s",
                     frames, RUN_FRAMES, saw_input ? "seen" : "none yet");
            vita2d_pgf_draw_text(font, 48, 492, RGBA8(255, 255, 255, 255),
                                 1.2f, line);
        }

        vita2d_end_drawing();
        vita2d_swap_buffers();
        frames++;
    }

    char summary[128];
    snprintf(summary, sizeof(summary),
             "lbpt-test: drew %d frames, input %s", frames,
             saw_input ? "seen" : "not seen");
    log_line(summary);

    FILE *marker = fopen(MARKER_PATH, "w");
    if (marker) {
        fprintf(marker, "ok frames=%d\n", frames);
        fclose(marker);
        log_line("lbpt-test: marker written");
    } else {
        log_line("lbpt-test: marker FAILED");
    }

    if (font) {
        vita2d_free_pgf(font);
    }
    vita2d_fini();
    log_line("lbpt-test: exit clean");
    sceKernelExitProcess(0);
    return 0;
}
