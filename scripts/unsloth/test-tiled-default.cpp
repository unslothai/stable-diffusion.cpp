// Default Q4_K kernel per CPU (ggml-patches/0086), from CPUID values, so no such CPU is needed.
#include "tiled-default.h"
#include <cstdio>
#include <cstring>

int main() {
    const struct {
        const char * name, * vendor;
        unsigned int family, model;
        bool linux_tiled, windows_tiled;
    } cpus[] = {
        { "Zen 3",              "AuthenticAMD", 0x19, 0x01, true,  true  },
        { "Zen 4",              "AuthenticAMD", 0x19, 0x11, true,  true  },
        { "Zen 5 EPYC",         "AuthenticAMD", 0x1a, 0x11, true,  true  },
        { "Zen 5 Ryzen AI Max", "AuthenticAMD", 0x1a, 0x70, true,  true  },
        { "Broadwell Xeon",     "GenuineIntel", 0x06, 0x4f, true,  false },
        { "Ice Lake Xeon",      "GenuineIntel", 0x06, 0x6a, true,  false },
        { "Emerald Rapids",     "GenuineIntel", 0x06, 0xcf, true,  false },
        { "Zen",                "AuthenticAMD", 0x17, 0x01, true,  false },
        { "Zen 2",              "AuthenticAMD", 0x17, 0x31, true,  false },
        { "Zen 6",              "AuthenticAMD", 0x1a, 0x50, true,  false },
        { "Haswell",            "GenuineIntel", 0x06, 0x3c, false, false },
        { "Skylake Xeon",       "GenuineIntel", 0x06, 0x55, false, false },
        { "Coffee Lake",        "GenuineIntel", 0x06, 0x9e, false, false },
        { "Comet Lake",         "GenuineIntel", 0x06, 0xa5, false, false },
        { "Rocket Lake",        "GenuineIntel", 0x06, 0xa7, false, false },
        { "Sapphire Rapids",    "GenuineIntel", 0x06, 0x8f, false, false },
        { "unknown Intel",      "GenuineIntel", 0x13, 0x01, false, false },
        { "unknown vendor",     "HygonGenuine", 0x19, 0x01, false, false },
    };
    int bad = 0;
    for (const auto & c : cpus) {
        unsigned int leaf0[4] = { 1, 0, 0, 0 };
        memcpy(&leaf0[1], c.vendor, 4);
        memcpy(&leaf0[3], c.vendor + 4, 4);
        memcpy(&leaf0[2], c.vendor + 8, 4);
        const unsigned int family = c.family > 0xf ? 0xf00 | (c.family - 0xf) << 20 : c.family << 8;
        const unsigned int leaf1  = family | (c.model & 0xf) << 4 | (c.model >> 4) << 16;
        const bool         amd    = !strcmp(c.vendor, "AuthenticAMD");
        const bool ok = ggml_cpu_tiled_default(leaf0, leaf1, false, true) == c.linux_tiled &&
                        ggml_cpu_tiled_default(leaf0, leaf1, true, true) == c.windows_tiled &&
                        ggml_cpu_tiled_default(leaf0, leaf1, false, false) == amd &&  // AVX-VNNI build, macOS: as before
                        !ggml_cpu_tiled_default(leaf0, leaf1, true, false);
        printf("%-4s %s\n", ok ? "ok" : "FAIL", c.name);
        bad += !ok;
    }
    return bad != 0;
}
