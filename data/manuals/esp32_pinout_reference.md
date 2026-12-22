# ESP32-DevKitC V4 (ESP32-WROOM-32E) Pinout and Integration Reference

> Synthetic integration reference for the Hybrid RAG demo. It follows the 38-pin ESP32-DevKitC V4 layout, but always verify your exact board revision before applying power.

## Board overview and power supply

The 38-pin ESP32-DevKitC V4 carries an ESP32-WROOM-32E module with 4 MB of SPI flash and a PCB antenna. The module uses 3.3 V logic. The Micro-USB port feeds a USB-to-UART bridge for flashing and serial console access; it is not a native USB peripheral port.

Power the board through exactly one of these three options at a time: the Micro-USB port, the 5V and GND header pins, or the 3V3 and GND header pins. Connecting USB and an external 5 V supply together, or feeding 5 V into the 3V3 pin, can damage the board and the power source.

The 3V3 pin is the output of the onboard 3.3 V regulator when the board is USB-powered. Its available current is limited by the regulator and USB supply, so use a separate 3.3 V regulator for relays, motors, LED strips, or many peripherals. Always connect the external supply ground to board GND. Never apply more than 3.6 V to any GPIO; the pins are not 5 V tolerant.

## Complete header pinout

### J2 header

| Pin | Name | Type | Function |
| --- | --- | --- | --- |
| 1 | 3V3 | Power | 3.3 V supply rail |
| 2 | EN | Input | Chip enable / reset |
| 3 | VP | Input only | GPIO36, ADC1_CH0 |
| 4 | VN | Input only | GPIO39, ADC1_CH3 |
| 5 | IO34 | Input only | GPIO34, ADC1_CH6 |
| 6 | IO35 | Input only | GPIO35, ADC1_CH7 |
| 7 | IO32 | I/O | GPIO32, ADC1_CH4, touch 9 |
| 8 | IO33 | I/O | GPIO33, ADC1_CH5, touch 8 |
| 9 | IO25 | I/O | GPIO25, ADC2_CH8, DAC 1 |
| 10 | IO26 | I/O | GPIO26, ADC2_CH9, DAC 2 |
| 11 | IO27 | I/O | GPIO27, ADC2_CH7, touch 7 |
| 12 | IO14 | I/O | GPIO14, ADC2_CH6, touch 6 |
| 13 | IO12 | I/O | GPIO12, ADC2_CH5, strapping MTDI |
| 14 | GND | Ground | Ground |
| 15 | IO13 | I/O | GPIO13, ADC2_CH4, touch 4 |
| 16 | D2 | I/O | GPIO9, internal flash SD2 |
| 17 | D3 | I/O | GPIO10, internal flash SD3 |
| 18 | CMD | I/O | GPIO11, internal flash CMD |
| 19 | 5V | Power | 5 V supply rail |

### J3 header

| Pin | Name | Type | Function |
| --- | --- | --- | --- |
| 1 | GND | Ground | Ground |
| 2 | IO23 | I/O | GPIO23 |
| 3 | IO22 | I/O | GPIO22 |
| 4 | TX | I/O | GPIO1, UART0 TX |
| 5 | RX | I/O | GPIO3, UART0 RX |
| 6 | IO21 | I/O | GPIO21 |
| 7 | GND | Ground | Ground |
| 8 | IO19 | I/O | GPIO19 |
| 9 | IO18 | I/O | GPIO18 |
| 10 | IO5 | I/O | GPIO5, strapping |
| 11 | IO17 | I/O | GPIO17 (see WROVER note) |
| 12 | IO16 | I/O | GPIO16 (see WROVER note) |
| 13 | IO4 | I/O | GPIO4, ADC2_CH0, touch 0 |
| 14 | IO0 | I/O | GPIO0, ADC2_CH1, boot strapping |
| 15 | IO2 | I/O | GPIO2, ADC2_CH2, strapping |
| 16 | IO15 | I/O | GPIO15, ADC2_CH3, strapping MTDO |
| 17 | D1 | I/O | GPIO8, internal flash SD1 |
| 18 | D0 | I/O | GPIO7, internal flash SD0 |
| 19 | CLK | I/O | GPIO6, internal flash CLK |

On ESP32-WROVER-based variants, GPIO16 and GPIO17 are reserved for the internal PSRAM and must not be used externally. They are available on the ESP32-WROOM-32E board described here.

## Reserved SPI flash pins

GPIO6, GPIO7, GPIO8, GPIO9, GPIO10, and GPIO11 are wired to the integrated SPI flash. They are broken out as CLK, D0, D1, D2, D3, and CMD near the USB connector, but they must not be used for external sensors, displays, or relays. Driving or loading these pins can corrupt firmware fetches, crash the chip, or prevent boot.

If a project needs an external SPI device, use the VSPI pins on GPIO18, GPIO19, GPIO23, and a separate chip-select GPIO. Never reassign GPIO6–GPIO11 in software.

## Input-only pins and pull resistors

GPIO34, GPIO35, GPIO36 (VP), and GPIO39 (VN) are input-only: they have no output driver and cannot generate PWM, I2C, or SPI signals. They also have no internal pull-up or pull-down resistors, so an external resistor is mandatory for a defined logic level. A 10 kΩ resistor to 3.3 V or GND is typical.

The remaining GPIOs have internal pull-ups and pull-downs, typically around 45 kΩ. For a normally-open push button, connect the button between the GPIO and GND, enable the internal pull-up in software, and treat a LOW reading as pressed. On an input-only pin such as GPIO34, add an external 10 kΩ pull-up to 3.3 V because the internal pull-up does not exist. Use software debounce of 20–50 ms for mechanical buttons.

GPIO34–GPIO39 are frequently used for analog sensors, battery dividers, and digital inputs, but not for outputs.

## Strapping pins at reset

Five pins are sampled during reset and therefore have special constraints: GPIO0, GPIO2, GPIO5, GPIO12, and GPIO15. External circuits on these pins can prevent the board from booting or from entering the serial bootloader.

- GPIO0 selects the boot mode. It is HIGH for normal SPI flash boot and LOW for serial download mode. Do not attach a device that holds it LOW at reset. The Boot button pulls it LOW.
- GPIO2 must be LOW or floating while entering serial download mode. Do not tie it HIGH with a strong pull-up or an output that is active at reset.
- GPIO12 (MTDI) selects the flash regulator voltage. HIGH at reset selects 1.8 V; the WROOM-32E flash requires 3.3 V, so an external pull-up on GPIO12 that is HIGH at reset can stop the board from booting.
- GPIO15 (MTDO) controls whether ROM boot messages are printed. A strong external pull-down at reset can silence the boot log; keep it free of loads that hold it LOW during reset.
- GPIO5 is an SDIO timing strap and can change state briefly during reset. Do not use it directly as a relay or motor driver enable.

The ESP32-DevKitC V4 reference design has a 5 V power LED and no general-purpose user LED. Some third-party clones fit a user LED to GPIO2. Check your board before assuming an LED is present or safe to repurpose.

## Recommended peripheral pin assignments

### I2C bus

The conventional Arduino I2C assignment is GPIO21 for SDA and GPIO22 for SCL. Both pins are bidirectional, 3.3 V logic, and are not strapping pins. Connect 4.7 kΩ pull-up resistors from SDA and SCL to 3V3 if the sensor breakout does not already provide them; do not enable large internal pulls instead of external resistors.

Keep the bus short and at 100 kHz or 400 kHz. The ESP32 can route I2C to almost any output-capable GPIO through the GPIO matrix, but GPIO21 and GPIO22 are the preferred defaults because they avoid strapping, flash, and input-only pins.

### SPI bus

The preferred general-purpose SPI bus is VSPI: SCK on GPIO18, MISO on GPIO19, MOSI on GPIO23, and chip select on GPIO5 by convention. Because GPIO5 is a strapping pin, many designs move chip select to GPIO4 or GPIO13 when the peripheral must stay deselected through reset. Use one chip-select pin per peripheral and keep all SPI signals at 3.3 V.

### UART

GPIO1 (TX) and GPIO3 (RX) form UART0 and are wired to the USB-to-UART bridge. They are used for flashing and the serial monitor, so avoid connecting external serial devices to them. For a GPS, cellular modem, or RS-485 transceiver, use UART2 on GPIO17 (TX) and GPIO16 (RX), or remap UART2 to other output-capable GPIOs.

### Analog inputs and DAC outputs

The ESP32 has two 12-bit ADC blocks. ADC1 channels are available on GPIO36 (CH0), GPIO39 (CH3), GPIO32 (CH4), GPIO33 (CH5), GPIO34 (CH6), and GPIO35 (CH7). ADC2 channels are available on GPIO4 (CH0), GPIO0 (CH1), GPIO2 (CH2), GPIO15 (CH3), GPIO13 (CH4), GPIO12 (CH5), GPIO14 (CH6), GPIO27 (CH7), GPIO25 (CH8), and GPIO26 (CH9).

On classic ESP32 hardware, ADC2 is shared with the Wi-Fi radio and cannot be used while Wi-Fi is active. A reading taken on GPIO25, GPIO26, or GPIO27 while Wi-Fi is connected will fail or return invalid data. When the application needs both Wi-Fi and analog sensing, use ADC1 pins (GPIO32–GPIO39) for the sensors.

Analog inputs accept 0–3.3 V only. Use a resistor divider and an external clamping circuit before measuring a 5 V or 12 V source. For a battery, divide the voltage so the maximum is below 3.3 V and calibrate the reading in software. GPIO25 and GPIO26 can also act as the two 8-bit DAC outputs when analog output is required.

## Safe GPIO selection checklist

For general digital I/O, prefer GPIO4, GPIO13, GPIO14, GPIO16, GPIO17, GPIO18, GPIO19, GPIO21, GPIO22, GPIO23, GPIO25, GPIO26, GPIO27, GPIO32, and GPIO33. Among these, GPIO21 and GPIO22 are the I2C default, GPIO18/19/23 are the VSPI default, and GPIO25/26/27 are ADC2 pins that are unavailable as analog inputs while Wi-Fi is active.

Avoid GPIO6–GPIO11 entirely because they are flash pins. Use GPIO34–GPIO39 only as inputs. Treat GPIO0, GPIO2, GPIO5, GPIO12, and GPIO15 as strapping pins and check their reset state before connecting anything to them. Every GPIO has an absolute maximum current of 40 mA; keep continuous loads well below that, add a 330 Ω series resistor for a status LED, and use a transistor or MOSFET driver for relays, solenoids, and motors.

A quick bring-up test is to upload a blink sketch that toggles GPIO4 once per second with an external LED and 330 Ω resistor to GND. If the sketch upload fails, hold Boot (GPIO0 LOW), press EN, release EN, then release Boot; if upload still fails, disconnect anything connected to GPIO0, GPIO2, GPIO12, and GPIO15 and retry.
