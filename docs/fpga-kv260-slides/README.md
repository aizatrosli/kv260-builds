# How an FPGA works, seen through the KV260 (slides)

A 29-slide deck about FPGAs, explained through the KV260. About 80% of the text is in the ASD-STE100 Simplified Technical English style.

| File | What it is |
|---|---|
| [`slides.pdf`](slides.pdf) | All 29 slides as a PDF. Open this one first. |
| [`slides.html`](slides.html) | The same slides as one HTML page. Open it in a browser. Use the arrow keys to move between slides. The fonts load from Google Fonts. |
| `source/` | The editable source. `deck.json` sets the slide order, `deck.css` holds the shared styles, and `slides/<id>.html` holds one slide each. Speaker notes are in each slide's `<aside>`. |
| `build.js` | Builds `slides.html` and `slides.pdf` from `source/`. |

## Contents

1. **Hardware.** The difference between a CPU and an FPGA. Then the KV260 kit, the PS and the PL, LUTs and flip-flops, DSP48E2, BRAM and URAM, the memory hierarchy, AXI, and clocks and CDC.
2. **Lifecycle.** Eight steps: specify, RTL, Verilator simulation, synthesis, implementation, timing closure, bitstream (`bootgen`, `.dtbo`, `shell.json`), then deploy with `xmutil`/`fpgautil` and debug with an ILA.
3. **Gotchas.** Six RTL errors and six KV260 board errors. The board errors come from `tpu-stack/bringup/BRINGUP.md`.
4. **Speed.** The throughput equation, pipelining, parallelism, memory bandwidth and DMA, and control overlap. tpuv1 is the worked example, using numbers from `jepa-tpu/` and `tpu-stack/perfmodel/`.

Each slide names its source. Board facts come from AMD documents: DS986, DS987, UG1089, UG1085, UG574/573/579, UG901/904/906/908 and UG949. Speed numbers come from simulation or from the tpuperf model. None of them has been measured on a board yet.

Not checked on hardware: the `fpgautil -R` flag, and the ILA step that refreshes the device without programming it again. Both come from general Kria practice. Nothing in this repo uses either one yet.

## Rebuild

```sh
cd docs/fpga-kv260-slides
node build.js        # needs Playwright with Chromium; without it, only slides.html is written
```

There is also an online copy of the deck that you can edit. It is a private claude.ai artifact, so you must share it before other people can open it.
