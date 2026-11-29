# kv260-builds

FPGA projects for the AMD Kria **KV260 Vision AI Starter Kit**: a TPU running a tiny JEPA encoder, the software stack around it, an I3C/MCTP bus generator with matching logic-analyzer decoders, and an educational trading bot.

So far, all of them have been verified in simulation only, not on a board. Each project's README says exactly what has been checked.

- [Projects in this repo](#projects-in-this-repo)
- [KV260 at a glance](#kv260-at-a-glance)
- [K26 SOM and the XCK26 MPSoC](#k26-som-and-the-xck26-mpsoc)
- [Carrier card I/O](#carrier-card-io)
- [GPIO and pin details](#gpio-and-pin-details)
- [Power](#power)
- [Boot, thermal and mechanical](#boot-thermal-and-mechanical)
- [What is not covered here](#what-is-not-covered-here)
- [Sources](#sources)

---

## Projects in this repo

| Folder | What it is | Status |
|---|---|---|
| [`jepa-tpu/`](jepa-tpu/README.md) | The [tpuv1](https://github.com/ilmiahmad/tpuv1) 16x16 systolic-array TPU, simulated with Verilator, plus a tiny I-JEPA ViT encoder (1.2 M params, INT8) quantized bit-exactly for it. It also has a vector unit for softmax, GELU and LayerNorm. | Simulation: tpuv1 testbenches pass, and the RTL matches the integer reference. About 6 ms/image is estimated. |
| [`tpu-stack/`](tpu-stack/README.md) | The software around the TPU. It includes `tpuquant` (PyTorch to INT8/INT4 PTQ), `tpucc` (graph compiler to the tpuv1 ISA), `tpuperf` (cycle model and XCK26 resource estimator), `tpurt` (host runtime with sim, mock and board backends), and a KV260 bring-up guide. | About 190 Python tests pass. Board backends wait for hardware. |
| [`i3c-mctp/`](i3c-mctp/docs/README.md) | An I3C Basic SDR controller and MCTP-over-I3C packet generator for the PL, controlled over AXI4-Lite. It drives the PMOD header. The folder also has [sigrok/PulseView decoders](i3c-mctp/sigrok/README.md) for I3C SDR, MCTP-over-I3C, MCTP and AMD APML (SB-RMI/SB-TSI). | Verilator simulation. Not yet synthesized or run on a board. |
| `fpga-trading/` (in [PR #2](https://github.com/aizatrosli/kv260-builds/pull/2), not merged yet) | An educational, paper-trading-only BTC/MYR bot for Luno, split the way HFT firms split FPGA and software work. It has an RTL order book and feature engine, an INT8 MLP predictor on the tpuv1 TPU, and a simulated exchange with a risk gate. It places no real orders. | Simulation. RTL is bit-exact against the golden model. |
| [`docs/fpga-kv260-slides/`](docs/fpga-kv260-slides/README.md) | A 29-slide deck, "How an FPGA works, seen through the KV260" ([PDF](docs/fpga-kv260-slides/slides.pdf)). It covers the PS and the PL, the development lifecycle from Verilator to `xmutil`, common gotchas, and how to make a design faster. The text is about 80% ASD-STE100 style. | Documentation. Every fact names its AMD or repo source. |

---

## KV260 at a glance

The kit is a **non-production K26 SOM** with a fansink, on a vision-focused **carrier card** (DS986 Summary). There are two carrier revisions, 1.0 and 2.0. Some jumpers exist only on rev 2.0 (UG1089 Interfaces).

| Item | KV260 value | Source |
|---|---|---|
| SKU | SK-KV260-G (XCK26-C, commercial, encryption enabled). The -ED variant is discontinued. | DS986 Ordering Information |
| SoC | Zynq UltraScale+ MPSoC **XCK26-SFVC784-2LV** | DS987 Functional Overview |
| Logic cells / LUTs / FFs | 256,200 / 117,120 / 234,240 | DS987 Programmable Logic |
| DSP slices | 1,248 | DS987 Programmable Logic |
| Block RAM / UltraRAM | 144 x 36 Kb (5.1 Mb) / 64 x 288 Kb | DS987 Programmable Logic |
| DDR | 4 GB DDR4, non-ECC, "4 x 512 Mb x 16 bit", 64-bit wide at 2400 Mb/s | DS986 Product Details; DS987 Functional Overview |
| Boot storage | 512 Mb (64 MB) QSPI on the SOM, plus a microSD card on the carrier. **The KV260's SOM has no eMMC fitted.** | DS986 Product Details; DS987 QSPI |
| Security | MPSoC hardware root of trust (secure boot) and Infineon TPM 2.0 (measured boot) | DS986 Product Details |
| ISP | onsemi AP1302 13 MP ISP | DS986 Product Details |
| Cameras | 2x IAS MIPI, 1x Raspberry Pi camera | DS986 Product Details |
| Display | 1x DisplayPort 1.2a, 1x HDMI 1.4 | DS986 Product Details |
| USB | 4x USB 3.0 (two dual connectors, U44 and U46) | DS986; UG1089 Interfaces |
| Ethernet | 1x 10/100/1000 Mb/s RJ45 | DS986; UG1089 |
| Expansion | 1x Digilent Pmod 2x6 (12-pin) | DS986; UG1089 |
| Power in | +12 V, 3 A, barrel jack (2.5 mm ID, 5.5 mm OD, center positive) | DS986 Power and Electrical |
| Size / weight | 123 x 140 x 36 mm / 205 g | DS986 Mechanical |

---

## K26 SOM and the XCK26 MPSoC

The K26 is a custom Zynq UltraScale+ MPSoC that "runs optimally (and exclusively) on the K26 SOM". It has a -2 speed grade and is an LV part, with VCCINT = 0.72 V. The commercial K26C uses the -2LE grade, and the industrial K26I uses -2LI (DS987 Functional Overview, Supported I/O Standards, Vivado Device Model).

### Processing system (PS)

| Block | Spec (DS987 Processing System) |
|---|---|
| **APU** | Quad-core Arm Cortex-A53, FMAX 1333 MHz, with L2 cache, SIMD, VFP4 floating point and crypto extensions |
| **RPU** | Dual-core Arm Cortex-R5F with FPU, FMAX 533 MHz. Runs split or lock-step. |
| **GPU** | Arm Mali-400 MP2, FMAX 600 MHz |
| PMU | Platform management unit, for SOM power and subsystem management |
| DDRC | DDR controller with configurable QoS |
| System Monitor | ADC with threshold checks on supplies and temperature |
| RTC | Real-time clock, with optional battery backup through `VCC_BATT` |

PS peripherals you can route through the MIO (DS987 MIO Peripherals):

- 4x PS-GTR transceivers at up to 6.0 Gb/s, for PCIe Gen2, SATA, USB 3.0, DisplayPort 1.2, SGMII and Ethernet.
- 4x tri-speed GEM Ethernet MACs with IEEE 1588.
- DisplayPort controller with DMA, buffer manager, rendering block and audio mixer.
- 2x CAN 2.0A/B.
- 2x USB 3.0/2.0 controllers (device, host or OTG).
- PCIe 2.1, x1/x2/x4, Gen1/Gen2.
- One SD 3.0/SDIO/eMMC 4.51 controller for the carrier. The other one is reserved for the SOM eMMC.
- 2x UART at up to 1 Mb/s.
- 1x SPI for the carrier, with 3 chip selects. A second SPI is reserved for the TPM.
- SATA, 2 channels at up to 6 Gb/s.
- I2C at up to 400 kb/s.

Security blocks (DS987 Security Features):

- The configuration security unit (CSU) handles secure boot and tamper monitoring.
- Hardware crypto: SHA-3/384, AES-GCM-256 and an RSA exponential multiplier.
- Key storage: eFUSEs and BBRAM.
- Each device has a 96-bit device DNA.

### Programmable logic (PL)

From DS987 "Programmable Logic", Table 1:

| Resource | K26 |
|---|---|
| System logic cells | 256,200 |
| CLB flip-flops | 234,240 |
| CLB LUTs | 117,120 |
| Distributed RAM | 3.5 Mb |
| Block RAM | 144 x 36 Kb = 5.1 Mb |
| UltraRAM | 64 blocks, each 288 Kb, dual port, 72 bits wide, with ECC |
| DSP slices | 1,248 (27x18 signed multiplier with a 48-bit adder/accumulator) |
| CMTs | 4 |
| **VCU** | 1. Supports simultaneous H.264 and H.265 encode and decode. |
| HDIO | 69 pins. Supports 1.2 V to 3.3 V rails. |
| HPIO | 116. Differential pairs supporting 1.0 V to 1.8 V rails. |
| GTH transceivers | 4, at up to 12.5 Gb/s |
| Transceiver fractional PLLs | 8 |
| PCIe (PL) | 1, in addition to the PS PCIe controller |

On-chip block memory totals 144 x 36 Kb of BRAM plus 64 x 288 Kb of URAM, which is 23,616 Kb, or about 2.9 MB. This repo computed that from the table above. It is the budget that `jepa-tpu/` and `tpu-stack/perfmodel` plan around.

### SOM memory and on-board devices

| Device | Spec | Source |
|---|---|---|
| DDR4 | 4 GB, 64-bit, 2400 Mb/s, on MIO bank 504 | DS987 Functional Overview, Functional Interfaces |
| QSPI | 512 Mb (64 MB), clock up to 40 MHz, MIO[5:0]. Blank from the factory; the KV260 ships with boot firmware in it. | DS987 QSPI; DS986 Firmware |
| eMMC | 16 GB on production K26 SOMs (MIO[23:13]). **Not populated on the KV260's SOM.** | DS987 eMMC; DS986 Product Details note |
| EEPROM | 64 Kb, read-only, with IPMI FRU records | DS987 EEPROM |
| TPM | Infineon OPTIGA TPM 2.0 on SPI (MIO[11:9], MIO[6]). Not preloaded. Reset is tied to `PS_POR_L`. | DS987 Functional Interfaces, Security |

SOM I2C bus addresses, 7-bit, on PS I2C at MIO[25:24] (DS987 I2C Bus Interface):

| Address | Device |
|---|---|
| 0x50, 0x58 | SOM EEPROM |
| 0x30, 0x31 | DA9062 PMIC |
| 0x32 | DA9130 PMIC |
| 0x33 | DA9131 PMIC |
| 0x68 | PL power domain monitor |
| 0x70 | PS power domain monitor |
| 0x40 | INA260 current sensor on `VCC_SOM`. This is a KV260 carrier device (DS986 Power and Electrical). |

### SOM connectors and I/O banks

The SOM plugs in through two Samtec AcceleRate HD 240-pin connectors (0.635 mm pitch, 4 rows), called **SOM240_1** and **SOM240_2** (DS987 SOM Connector Overview). The interfaces are split across them like this (DS987 Functional Interfaces; HPIO, HDIO and GTH sections):

| Bank | Type | Pins | VCCO range | Connector |
|---|---|---|---|---|
| MIO 501 | PS MIO | MIO[30:26], MIO[51:38]: 19 user pins. MIO[34:32] are reserved for the PMU. | 1.8 V, fixed, from the SOM | SOM240_1 |
| MIO 502 | PS MIO | MIO[77:52]: 26 user pins | 1.8 V, fixed, from the SOM | SOM240_1 |
| HDA (45) | PL HDIO | HDA[20:0], 21 single-ended. HDA00/08/16 are clock-capable. | 1.2–3.3 V (`VCCO_HDA`) | SOM240_1 |
| HDB (43), HDC (44) | PL HDIO | 24 each | 1.2–3.3 V | SOM240_2 |
| HPA (66) | PL HPIO | HPA[14:0] P/N + CLK0. Up to 3 MIPI links. | 1.0–1.8 V (`VCCO_HPA`) | SOM240_1 |
| HPB (65), HPC (64) | PL HPIO | HPx[19:0] P/N + CLK0. Up to 4 MIPI links each. | 1.0–1.8 V | SOM240_2 |
| PS-GTR 505 | PS SerDes | 4 lanes, 6 Gb/s | — | SOM240_1 |
| GTH 224 | PL SerDes | 4 lanes, 12.5 Gb/s | — | SOM240_2 |

Maximum data rates are 250 Mb/s on MIO, 250 Mb/s on HDIO and 2.5 Gb/s on HPIO (DS987 MIO Banks, HDIO, HPIO). The SOM supports every I/O standard of a bank except VREF-based ones. Pull-ups are disabled and pins are 3-stated during power-up and configuration (DS987 Supported I/O Standards).

The KV260 Vivado board files define only `som240_1_connector`, so on this kit the PL is reachable through **HDA (bank 45), HPA (bank 66), MIO 501/502 and PS-GTR**. HDB, HDC, HPB, HPC and GTH are on SOM240_2, which the KV260 carrier does not use. This comes from XilinxBoardStore `kv260_carrier/1.3/board.xml`, not from a schematic. See [`i3c-mctp/docs/research/kv260_report.md`](i3c-mctp/docs/research/kv260_report.md) §4.

---

## Carrier card I/O

From UG1089 "Interfaces", Table 1. CC = carrier card, SOM = on the SOM. "Rev 2 only" means the item is absent on carrier rev 1.0.

| Ref | Interface | Notes |
|---|---|---|
| CC **J2** | **Pmod**, Digilent 2x6 | The only general-purpose PL GPIO header. See [Pmod pinout](#pmod-j2-pinout). |
| CC **J3** | JTAG | Direct JTAG. Bypasses the FTDI. |
| CC J20 | JTAG boot-mode jumper (rev 2 only) | When fitted, boots from JTAG instead of QSPI. Not populated by default. |
| CC **J4** | FTDI USB 2.0: UART + JTAG | Integrated JTAG and device UART over USB 2.0 |
| CC **J6** | DisplayPort | DP 1.2a video out (DS986) |
| CC **J5** | HDMI | HDMI 1.4 video out (DS986) |
| CC **J7** | IAS0 camera | onsemi IAS module, 4 MIPI lanes, into the **AP1302 ISP** (sensor 0) |
| CC J18 | IAS0 AF jumper (rev 2 only) | Pins 1-2 fitted by default. Enables auto-focus power on IAS0. |
| CC **J8** | IAS1 camera | onsemi IAS module, 4 MIPI lanes, **directly to HPA bank 66** |
| CC J19 | IAS1 AF jumper (rev 2 only) | Not populated |
| CC **J9** | Raspberry Pi camera | 15-pin, 2 MIPI lanes, directly to HPA bank 66 |
| CC **J10** | Ethernet RJ45 | 1 Gb/s |
| CC **J11** | microSD | Secondary boot device. SDHC cards are recommended. |
| CC **U44, U46** | USB 3.0 | Two stacked dual ports, so 4 ports in total. USB 2.0 compatible. |
| CC J12 | 12 V DC input jack | |
| CC J13 | Fan power | 12 V. Keyed connector. |
| CC SW1 | Firmware update button (FWUEN) | Forces recovery mode at power-on. Also gates remote boot-firmware updates. |
| CC SW2 | Reset button | Asserts `POR_B` / `PS_POR_L` |
| CC J21 | PMU reset jumper (rev 2 only) | Not populated. Enables a PMU-commanded POR_B. |
| CC DS1–DS6 | Power status LEDs | Green means good |
| SOM DS34 / DS35 / DS36 | PS done / heartbeat / PS status LEDs | Heartbeat is driven by the APU |

**There is no Raspberry Pi 40-pin GPIO header on the KV260.** The only Raspberry Pi item is the J9 camera connector. The KR260 is the Kria kit with a Pi header (UG1089 Table 1; [kv260_report.md](i3c-mctp/docs/research/kv260_report.md) §2).

AMD has functionally tested these peripherals (UG1089 Supported Peripherals):

- AR1335 and AR0144 IAS modules on J7, and AR1335 on J8.
- Raspberry Pi Camera Module v2 on J9.
- Digilent I2S2 audio Pmod (SKU 410-379) on J2.
- Logitech BRIO USB camera.

---

## GPIO and pin details

All the PL pins below are in **HDIO bank 45 (HDA)**. Package LOCs come from AMD's official constraint files, which agree with each other:

- [Kria-PYNQ `base.xdc`](https://github.com/Xilinx/Kria-PYNQ).
- [kria-vitis-platforms `kv260_bist/xdc/pin.xdc`](https://github.com/Xilinx/kria-vitis-platforms).
- [XilinxBoardStore](https://github.com/Xilinx/XilinxBoardStore) `kv260_som/1.4/part0_pins.xml`.

The HDA-number-to-SOM240 pin mapping is from DS987 "SOM240_1 Signal Names". The full cross-check is in [`i3c-mctp/docs/research/kv260_report.md`](i3c-mctp/docs/research/kv260_report.md).

### Pmod J2 pinout

| XDC port | SOM240_1 pin / signal | Package pin | FPGA pin name |
|---|---|---|---|
| `pmod[0]` | A17 / HDA11 | **H12** | IO_L4N_AD12N_45 |
| `pmod[1]` | D20 / HDA12 | **E10** | IO_L7P_HDGC_45 |
| `pmod[2]` | D21 / HDA13 | **D10** | IO_L7N_HDGC_45 |
| `pmod[3]` | D22 / HDA14 | **C11** | IO_L9P_AD11P_45 |
| `pmod[4]` | B20 / HDA15 | **B10** | IO_L9N_AD11N_45 |
| `pmod[5]` | B21 / HDA16_CC | **E12** | IO_L8P_HDGC_45 |
| `pmod[6]` | B22 / HDA17 | **D11** | IO_L8N_HDGC_45 |
| `pmod[7]` | C22 / HDA18 | **B11** | IO_L10P_AD10P_45 |

```tcl
# AMD's own constraint for these pins (kv260_bist pin.xdc)
set_property IOSTANDARD LVCMOS33 [get_ports PMOD_GPIO_tri_io[*]]
set_property SLEW SLOW           [get_ports PMOD_GPIO_tri_io[*]]
set_property DRIVE 4             [get_ports PMOD_GPIO_tri_io[*]]
```

- **Voltage.** Every official design uses LVCMOS33 on bank 45, so the pins are 3.3 V logic. DS987 allows 1.2–3.3 V on `VCCO_HDA`, and the carrier sets the actual value. The Pmod supply pin is 3.3 V, 100 mA (UG1089 Power). The exact rail has not been checked against the schematic.
- **Drive and slew.** UG1091 recommends 4 mA and slow slew for HDIO when carrier traces are 8 inches or shorter. LVCMOS33 can also use 8, 12 or 16 mA (UG571).
- **Speed.** HDIO tops out at 250 Mb/s. At 4 mA drive, the limit is 125 Mb/s (DS987; UG571 Table 3-2).
- **Pull-ups.** The internal pull-ups source 75–190 µA at 3.3 V (DS925), which is far too weak for I2C or I3C. Fit external pull-ups.
- **Physical pin numbers.** The mapping from `pmod[i]` to J2 pins 1–12 is not in any public AMD document. Digilent convention puts [0..3] on pins 1–4 and [4..7] on pins 7–10, but nobody has checked that against the KV260 schematic.

### Other bank-45 and camera pins used by the carrier

| Function | Package pin | Signal | Source |
|---|---|---|---|
| Fan enable (`fan_en_b`, active low) | A12 | HDA20 | bist pin.xdc; UG1089 Fan |
| AP1302 ISP reset | J11 | HDA02 | bist pin.xdc |
| AP1302 standby | J10 | HDA04 (the XDC comment says HDA03) | bist pin.xdc; part0_pins.xml |
| IAS sensor shutdown | K13 | HDA05 (the XDC comment says HDA04) | bist pin.xdc; part0_pins.xml |
| Raspberry Pi camera enable | F11 | HDA09 | bist pin.xdc |
| Camera I2C SCL / SDA, through an I2C switch to the AP1302, AR1335 and Pi camera | G11 / F10 | HDA00 / HDA01 | bist pin.xdc |
| MIPI ISP (J7 via AP1302), CLK P/N + 4 lanes | G1/F1; D0 E1/D1, D1 F2/E2, D2 G3/F3, D3 E4/E3 | HPA bank 66 | bist pin.xdc |
| MIPI IAS1 (J8), CLK P/N + 4 lanes | C1/B1; D0 A2/A1, D1 B3/A3, D2 B4/A4, D3 D4/C4 | HPA bank 66 | bist pin.xdc |
| MIPI Pi camera (J9), CLK P/N + 2 lanes | D7/D6; D0 E5/D5, D1 G6/F6 | HPA bank 66 | bist pin.xdc |

The I3C generator in this repo uses the Pmod pins. Its constraints are in [`i3c-mctp/constraints/kv260_pmod_i3c.xdc`](i3c-mctp/constraints/kv260_pmod_i3c.xdc).

---

## Power

### Kit

| Parameter | Value | Source |
|---|---|---|
| DC input | +12 V, 3 A. AMD suggests the CUI SMI36-12-V-P6 adapter, which is not included. | DS986 Power; UG1089 Power |
| SOM supply (`VCC_SOM`) | +5 V, 3 A, made by the carrier's on-board regulator | DS986 Power |
| SOM telemetry | INA260 at I2C 0x40 on `VCC_SOM`, read by `platformstats` | DS986 Power |
| USB 3.0 | 5 V, 900 mA per port with individual power switches, 2.1 A total across all four | DS986; UG1089 |
| Pmod | 3.3 V, 100 mA | DS986 |
| Raspberry Pi camera | 3.3 V | DS986 |
| IAS connectors 0 and 1 | 2.75 V, 1.8 V and 1.2 V rails | DS986 |
| MPSoC application budget | 10 W, which the fansink can cool without extras | UG1089 Fan and Heat Sink |
| Cooling capacity | Active fansink, up to 15 W dissipation | DS986 Thermal |

### SOM power rails (from the carrier into the SOM)

| Rail | Range | Max current | Use |
|---|---|---|---|
| `VCC_SOM` | 5 V (4.75–5.25 V, 50 mV p-p max noise) | 4 A across the connectors. The SOM draws at most 3 A. | Main input |
| `VCC_BATT` | 1.20–1.50 V | 150–3650 nA | RTC backup |
| `VCCO_HPA/HPB/HPC` | 1.00–1.80 V | 1.0 A each | HPIO banks 66 / 65 / 64 |
| `VCCO_HDA/HDB/HDC` | 1.20–3.30 V | 1.0 A each | HDIO banks 45 / 43 / 44 |

From DS987 "SOM Connector Power Pins". VCCO at the connector must be within +3% / –2% of the nominal value for the chosen I/O standard.

### Sequencing and reset

From DS986 "Power and Electrical" and DS987 "Power Sequencing":

1. 12 V comes in, and the carrier makes 5 V, which powers `VCC_SOM`.
2. When 5 V is good, the carrier deasserts `POWER_OFF_C2M_L`, and the SOM sequences its own rails.
3. The SOM asserts `VCCOEN_PS_M2C`, and the carrier turns on its PS-side rails. The SOM then asserts `VCCOEN_PL_M2C`, and the carrier turns on its PL-side rails and every HPIO/HDIO VCCO.
4. `PS_POR_L` stays low until PS power-good. Carrier I/O resets are released 25 ms after the PS and PL domains are stable.

You can switch the PL power domain off and on at runtime by writing register 0x08 of the PL power monitor (I2C 0x68): 0x00 turns it off, 0x3E turns it on. `xmutil` has this as `som-pwrctl` (DS987 PL Power Domain Control). Driving MIO34 from high to low powers the whole SOM down (DS987 Software Controlled Power Down).

---

## Boot, thermal and mechanical

- **Boot.** The carrier fixes the boot mode to **QSPI32** (`PS_MODE` = 0010). The QSPI holds BOOT.BIN, which contains the FSBL, PMU firmware, ATF and U-Boot, in an A/B redundant layout. U-Boot then hands off to the OS on the microSD card. A production SOM can boot from eMMC with `PS_MODE` = 0110 (UG1089 Boot Devices; DS987 Boot Sources).
- **Tools on the board.** `xmutil` is the platform utility. It has `getpkgs`, `listapps`, `loadapp`, `unloadapp` and boot-firmware update. The boot image recovery tool runs over Ethernet when SW1 is held at power-on (UG1089).
- **Temperatures.** The kit's operating range is 0–35 °C, and AMD treats it as lab-only guidance. Storage is 0–70 °C, and operating humidity is 8–90% non-condensing (DS986 Thermal). The production K26C is rated 0–85 °C junction, and the K26I is rated –40 to 100 °C (DS987 Mechanical and Thermal).
- **Dimensions.**
  - Kit: 123 x 140 x 36 mm.
  - SOM with fansink: 60 x 77 x 27 mm.
  - Carrier: 123 x 140 x 23 mm.
  - Bare SOM: 77 x 60 x 10.9 mm, 58 g.
  - Sources: DS986 Mechanical; DS987 Mechanical Dimensions.
- **Tool support.** Vivado board files exist for the KV260 starter kit, SM-K26-XCL2GC and SM-K26-XCL2GI. Vitis base platforms are in [kria-vitis-platforms](https://github.com/Xilinx/kria-vitis-platforms) (UG1089 Xilinx Tools Integration).

---

## What is not covered here

Some details need the KV260 carrier schematic (XTP682), XDC (XTP686) or BOM (XTP713), and AMD keeps those behind an account login. They are left out here rather than guessed:

- Which MIO pins and PS-GTR lanes carry USB, Ethernet, DisplayPort, the UART and the SD card.
- The Ethernet PHY, USB hub and HDMI transmitter part numbers.
- The physical J2 pin numbers, and any series resistors, ESD protection or level shifters on the Pmod.

---

## Sources

All of these are from docs.amd.com and were read on 2026-11-28.

| Doc | Title | Version |
|---|---|---|
| [DS986](https://docs.amd.com/r/en-US/ds986-kv260-starter-kit) | Kria KV260 Vision AI Starter Kit Data Sheet | 1.3, 2025-06-25 |
| [DS987](https://docs.amd.com/r/en-US/ds987-k26-som) | Kria K26 SOM Data Sheet | 1.6, 2026-03-25 |
| [UG1089](https://docs.amd.com/r/en-US/ug1089-kv260-starter-kit) | Kria KV260 Vision AI Starter Kit User Guide | 1.4, 2025-06-25 |
| [UG1091](https://docs.amd.com/r/en-US/ug1091-carrier-card-design) | Kria SOM Carrier Card Design Guide | 1.7, 2026-07-28 |
| [DS925](https://docs.amd.com/r/en-US/ds925-zynq-ultrascale-plus), [UG571](https://docs.amd.com/v/u/en-US/ug571-ultrascale-selectio) | Zynq UltraScale+ DC/AC characteristics; UltraScale SelectIO | I/O levels, drive and pull-ups only |

The pin-level data comes from AMD's GitHub repositories:

- [Xilinx/kria-vitis-platforms](https://github.com/Xilinx/kria-vitis-platforms): `kv260/platforms/kv260_bist/xdc/pin.xdc`.
- [Xilinx/Kria-PYNQ](https://github.com/Xilinx/Kria-PYNQ): `kv260/base/vivado/constraints/base.xdc`.
- [Xilinx/XilinxBoardStore](https://github.com/Xilinx/XilinxBoardStore), branch 2022.2: `kv260_carrier/1.3`, `kv260_som/1.4`.
