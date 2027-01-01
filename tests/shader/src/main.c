/* Synthetic GXP shader experiment: compile our own Cg shaders with the open
 * libvcg at runtime (no Sony compiler), draw with them through SceGxm via
 * vgx, and probe the Sony SceShaccCg path for comparison. Original code. */
#include <psp2/io/fcntl.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/shacccg.h>
#include <psp2/sysmodule.h>
#include <stdio.h>
#include <string.h>

#include <libvcg.h>
#include <vgx.h>

static SceUID logfd = -1;

static void log_line(const char *msg)
{
    if (logfd >= 0)
        sceIoWrite(logfd, msg, strlen(msg));
}

static const char *vertex_cg =
    "float4 main(float2 aPos : POSITION, float3 aColor : COLOR,\n"
    "            out float3 vColor : TEXCOORD0) : POSITION\n"
    "{\n"
    "    vColor = aColor;\n"
    "    return float4(aPos, 0.0, 1.0);\n"
    "}\n";

static const char *fragment_cg =
    "uniform float uBoost;\n"
    "float4 main(float3 vColor : TEXCOORD0) : COLOR\n"
    "{\n"
    "    float3 c = vColor * uBoost;\n"
    "    return float4(c, 1.0);\n"
    "}\n";

typedef struct {
    float x, y;
    float r, g, b;
} Vertex;

static void probe_shacccg(void)
{
    char buf[256];
    int ret = sceSysmoduleLoadModule(SCE_SYSMODULE_SHACCCG);
    snprintf(buf, sizeof(buf), "shacccg: load module ret=0x%08x\n", (unsigned)ret);
    log_line(buf);
    if (ret < 0)
        return;
    SceShaccCgCompileOptions options;
    sceShaccCgInitializeCompileOptions(&options);
    options.mainSourceFile = "frag.cg";
    options.targetProfile = SCE_SHACCCG_PROFILE_FP;
    options.entryFunctionName = "main";
    SceShaccCgCallbackList callbacks;
    sceShaccCgInitializeCallbackList(&callbacks, SCE_SHACCCG_TRIVIAL);
    const SceShaccCgCompileOutput *out =
        sceShaccCgCompileProgram(&options, &callbacks, 0);
    snprintf(buf, sizeof(buf),
             "shacccg: compile out=%p size=%u diagnostics=%d\n",
             (const void *)out, out ? out->programSize : 0,
             out ? out->diagnosticCount : -1);
    log_line(buf);
}

int main(void)
{
    char buf[512];
    logfd = sceIoOpen("ux0:data/lbps-test.log",
                      SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0777);
    log_line("lbps-test: start\n");

    void *vgxp = NULL, *fgxp = NULL;
    size_t vsize = 0, fsize = 0;
    char clog[512];
    vcgOptions vopts = {0};
    vopts.name = "vertex.cg";
    vopts.stage = VCG_STAGE_VERTEX;
    int vret = vcgCompile(vertex_cg, &vopts, &vgxp, &vsize, clog, sizeof(clog));
    snprintf(buf, sizeof(buf), "vcg: vertex ret=%d size=%u log=%s\n",
             vret, (unsigned)vsize, clog);
    log_line(buf);
    vcgOptions fopts = {0};
    fopts.name = "fragment.cg";
    fopts.stage = VCG_STAGE_FRAGMENT;
    int fret = vcgCompile(fragment_cg, &fopts, &fgxp, &fsize, clog, sizeof(clog));
    snprintf(buf, sizeof(buf), "vcg: fragment ret=%d size=%u log=%s\n",
             fret, (unsigned)fsize, clog);
    log_line(buf);
    if (vret != 0 || fret != 0) {
        log_line("lbps-test: vcg compile failed\n");
        return 1;
    }

    int ret = vgxInit(NULL);
    snprintf(buf, sizeof(buf), "vgx: init ret=%d\n", ret);
    log_line(buf);
    if (ret != 0)
        return 1;

    vgxVertexLayout layout;
    vgxVertexLayoutInit(&layout);
    vgxVertexLayoutAdd(&layout, 0, "aPos", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 0);
    vgxVertexLayoutAdd(&layout, 0, "aColor", SCE_GXM_ATTRIBUTE_FORMAT_F32, 3,
                       sizeof(float) * 2);
    vgxVertexLayoutSetStride(&layout, 0, sizeof(Vertex));

    vgxProgram prog;
    ret = vgxProgramInit(&prog, (const SceGxmProgram *)vgxp,
                         (const SceGxmProgram *)fgxp, &layout);
    snprintf(buf, sizeof(buf), "vgx: program init ret=%d\n", ret);
    log_line(buf);
    if (ret != 0)
        return 1;

    float boost = 1.0f;
    ret = vgxProgramSetUniformByName(&prog, VGX_STAGE_FRAGMENT, "uBoost", 1,
                                     &boost);
    snprintf(buf, sizeof(buf), "vgx: set uBoost ret=%d\n", ret);
    log_line(buf);

    Vertex *verts = vgxAlloc(VGX_MEM_VRAM, sizeof(Vertex) * 3);
    verts[0] = (Vertex){0.0f, 0.8f, 1.0f, 0.0f, 0.0f};
    verts[1] = (Vertex){-0.8f, -0.8f, 0.0f, 1.0f, 0.0f};
    verts[2] = (Vertex){0.8f, -0.8f, 0.0f, 0.0f, 1.0f};

    vgxRenderTargetSetClear(vgxGetScreen(), VGX_CLEAR_ALL, 0x102040FF, 1.0f);
    int frames = 0;
    for (int i = 0; i < 600; i++) {
        vgxFrameBegin();
        vgxFrameDrawOn(vgxGetScreen());
        vgxBindProgram(&prog);
        vgxBindVertexBuffer(0, verts);
        vgxSetDepthTest(0, SCE_GXM_DEPTH_FUNC_ALWAYS);
        int dret = vgxDrawArrays(SCE_GXM_PRIMITIVE_TRIANGLES, 0, 3);
        if (i == 0) {
            snprintf(buf, sizeof(buf), "vgx: draw ret=%d\n", dret);
            log_line(buf);
        }
        vgxFrameEnd();
        frames++;
    }
    vgxFinish();
    snprintf(buf, sizeof(buf), "lbps-test: drew %d frames\n", frames);
    log_line(buf);

    SceUID marker = sceIoOpen("ux0:data/lbps-test.ok",
                              SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0777);
    if (marker >= 0) {
        const char *text = "ok frames=600 shader=vcg\n";
        sceIoWrite(marker, text, strlen(text));
        sceIoClose(marker);
    }
    log_line("lbps-test: marker written\n");

    probe_shacccg();

    vgxProgramFini(&prog);
    vgxFini();
    vcgFree(vgxp);
    vcgFree(fgxp);
    log_line("lbps-test: exit clean\n");
    if (logfd >= 0)
        sceIoClose(logfd);
    return 0;
}
