# AuroraDrive AD-400 Variable Frequency Drive — Fault and Alarm Guide

> Synthetic technical manual for the Hybrid RAG demo. AuroraDrive is a fictional product line; do not use this document for real electrical work.

## Document scope and model identification

This guide covers firmware 2.4 and later on the AuroraDrive AD-400 family of three-phase variable frequency drives. The AD-400-2 series is rated for 200–240 V AC input, while the AD-400-4 series is rated for 380–480 V AC input. Both series use the same keypad and fault numbering.

The model code is printed on the nameplate below the input terminals, for example `AD-400-4-0075` for a 7.5 kW, 400 V class unit. Before diagnosing a fault, record the model code, firmware version (parameter `P9.01`), and the fault code shown on the keypad.

## Keypad, fault log, and reset behavior

A tripped drive stops the output, flashes the fault code (for example `F01`), and illuminates the red FAULT LED. The keypad shows one fault at a time. Pressing UP or DOWN while the fault is displayed cycles through the saved trip data: output current, DC bus voltage, heatsink temperature, and run hours at the moment of the trip.

To reset a fault, press and release STOP/RESET while the drive is stopped. If the underlying condition is still present, the drive refuses the reset and displays the fault again after approximately one second. Holding STOP/RESET for three seconds clears the fault history, but only when the drive is stopped and no fault is active.

Auto-restart is disabled by default (`P4.02 = 0`). Setting `P4.02` between 1 and 5 allows automatic restart attempts, with a 10-second wait between attempts. Auto-restart applies only to F03 undervoltage. It never retries F01, F02, F05, F07, or F08, because those faults require an inspection.

## Fault code reference

### F01 — Output overcurrent

F01 trips when the instantaneous output current exceeds 200% of the drive rated current for 2 ms, or when the current remains above 150% for 10 seconds. Typical causes are a phase-to-phase short in the motor cable, a shorted motor winding, an acceleration ramp shorter than the load can follow, incorrect motor nameplate data, or a failed IGBT power module.

Diagnose with the motor cable disconnected: megger each motor phase to ground at 500 V DC; a reading below 1 MΩ indicates moisture or insulation damage. Inspect terminals U/T1, V/T2, and W/T3 for loose strands or carbon tracking. If F01 reappears at zero speed immediately after power-up with no motor connected, the IGBT module has failed and the drive must be replaced.

### F02 — DC bus overvoltage

F02 trips when the DC bus exceeds 800 V DC on an AD-400-4 drive, or 400 V DC on an AD-400-2 drive. The usual cause is a deceleration ramp that is too short for a high-inertia load: the motor acts as a generator and pumps energy back into the DC bus. Other causes include a regenerating overhauling load and mains voltage transients.

Increase the deceleration time in `P0.03` and enable the dynamic braking chopper (`P5.03 = 1`) when a braking resistor is fitted. Connect the resistor between terminals +DC (P) and BR. Never connect a braking resistor directly across +DC and −DC. Minimum allowed resistance is 40 Ω for frames 1–3 and 16 Ω for frames 4–6; a lower resistance will overstress the chopper and cause F02 or chopper damage.

### F03 — DC bus undervoltage

F03 trips when the DC bus stays below 380 V DC for 2.0 seconds on an AD-400-4, or below 190 V DC for 2.0 seconds on an AD-400-2. Causes include loss of one input phase, a voltage sag on the supply, a loose input terminal, or a failed soft-charge circuit. Measure all three line-to-line input voltages and compare them with the nameplate range.

If the supply is healthy and all three input fuses are intact, check the DC bus with a meter; a value near 540 V DC is normal for a 400 V supply. A very low or slowly rising bus voltage points to the soft-charge resistor or contactor and requires service. F03 is the only fault eligible for automatic restart through `P4.02`. If nuisance trips occur only while a large motor on the same transformer starts, lengthen the ride-through time in `P4.05` or add line reactors.

### F05 — Drive overtemperature

F05 trips when the internal heatsink temperature exceeds 85 °C. The drive begins thermal derating at 75 °C (alarm `A01`) and reduces PWM carrier frequency if the temperature keeps rising. The ambient operating range is 0–40 °C at full load; above 40 °C the output current must be derated by 2% per °C, and operation above 50 °C is not permitted.

Check that the cooling fan runs whenever the drive is powered, clear dust from the heatsink fins with dry compressed air, and verify that the cabinet exhaust is not recirculating hot air. Never bypass the thermal switch or set `P9.04` above 85 °C. If the fan is silent and the heatsink is cool, the fan or its 24 V supply has failed.

### F06 — Motor overload (OL)

F06 is produced by the electronic thermal model, not by a motor thermistor. It trips after the estimated motor heating exceeds 105% of the thermal limit, following an inverse-time curve: 110% of the motor rated current for 60 seconds, or 150% for 3 seconds. The motor rated current must be entered in `P0.01` from the motor nameplate.

If the motor is not actually hot, check for mechanical binding, a worn bearing, or a misconfigured `P0.01`. If the motor is hot to the touch, reduce the load, improve ventilation, or select a larger drive. Never raise `P0.01` above the motor nameplate current to stop the trip.

### F07 — Ground fault

F07 trips when the sum of the three output currents exceeds 30% of the drive rated output current for 100 ms, indicating current returning to ground. It cannot be disabled or adjusted. Frequent causes are a damaged motor cable where it rubs a conduit entry, water in a junction box, or a motor winding with insulation failure.

With the drive isolated and the motor cable disconnected at both ends, test each phase to ground with a 500 V DC insulation tester. A reading below 1 MΩ means the cable or motor must be repaired. Do not attempt to reset F07 repeatedly while the fault persists; repeated ground-fault current can destroy the output stage.

### F08 — Motor thermistor fault

F08 is active only when `P1.09` is set to PTC. It trips when the thermistor circuit is open (resistance above 4 kΩ), shorted (resistance below 50 Ω), or when the motor PTC reaches its trip resistance. Check that the thermistor leads are landed on terminals TH1 and TH2, not on a digital input, and measure the cold resistance; a healthy PTC is typically 100–250 Ω at 25 °C.

F04 is reserved on firmware 2.x and is not generated by the drive.

## Parameter quick reference

| Parameter | Function | Range | Factory default |
| --- | --- | --- | --- |
| `P0.01` | Motor rated current | 0.1–400.0 A | Model dependent |
| `P0.02` | Acceleration time, 0 to rated frequency | 0.1–600.0 s | 10.0 s |
| `P0.03` | Deceleration time, rated frequency to 0 | 0.1–600.0 s | 10.0 s |
| `P0.04` | Motor rated frequency | 25.0–120.0 Hz | 50.0 Hz |
| `P1.01` | Run command source (0 keypad, 1 terminals, 2 Modbus) | 0–2 | 0 |
| `P1.09` | Motor temperature input (0 none, 1 PTC) | 0–1 | 0 |
| `P1.12` | Deceleration overvoltage stall control | 0–1 | 1 |
| `P4.02` | Auto-restart attempts for F03 | 0–5 | 0 |
| `P5.03` | Braking chopper enable | 0–1 | 0 |

When `P1.01 = 2`, the drive accepts run and speed commands over RS-485 Modbus RTU. The keypad STOP button remains active unless `P2.07` is changed.

## Modbus RTU fault registers

The AD-400 provides an RS-485 port on terminals A (+) and B (−). Factory communication settings are 9600 baud, 8 data bits, no parity, 1 stop bit (8N1), station address 1. Supported function codes are 03 (read holding registers), 06 (write single register), and 16 (write multiple registers).

Fault information is mapped to holding registers starting at 0x0400 (decimal 1024). Register 0x0400 returns the active fault as an integer: 0 means no fault, 1 = F01, 2 = F02, 3 = F03, 5 = F05, 6 = F06, 7 = F07, and 8 = F08. Register 0x0401 holds the most recent history code, 0x0402 holds DC bus voltage in 0.1 V units, 0x0403 holds output current in 0.1 A units, and 0x0404 holds heatsink temperature in whole degrees Celsius.

To reset a latched fault over Modbus, write 1 to command register 0x0500. The drive responds with an exception code 04 if the fault condition is still active.

## Diagnostic workflow

1. Record the fault code and read the captured trip data from the keypad or register 0x0400.
2. Isolate power and wait at least five minutes for the DC bus to discharge below 50 V DC before touching terminals.
3. Inspect input and output terminals for discoloration, loose lugs, and moisture.
4. For F01 or F07, disconnect the motor cable and megger the motor and cable.
5. For F02, verify `P0.03`, braking resistor wiring, and `P5.03`.
6. For F03, measure all three input line voltages and check input fuses.
7. For F05, verify fan operation and clean the heatsink.
8. For F06, compare `P0.01` with the motor nameplate and check the mechanical load.
9. Reset only after the cause has been corrected, then run the motor at low speed and observe current.
