use crate::crypto::blake2_generator::Blake2Generator;

use super::builder::{BuiltInstruction, create_built_instruction};
use super::decoder::{InstructionType, select_buffer};
use super::format::RawInstruction;
use super::instruction_info::instruction_info;
use super::registers::{
    RegisterInfo, available_destinations, available_sources, forced_add_rs_source, select_register,
};
use super::scheduler::Scheduler;

const MAX_DECODE_CYCLES: usize = 170;
const MAX_PROGRAM_SIZE: usize = 512;
const MAX_THROWAWAYS: usize = 256;
const LOOK_FORWARD: usize = 4;

#[derive(Debug)]
pub struct GeneratedProgram {
    pub instructions: Vec<RawInstruction>,
    pub decode_cycles: usize,
    pub cpu_latency: usize,
    pub multiplication_count: usize,
}

fn decoder_type(opcode: u8) -> InstructionType {
    match opcode {
        11 => InstructionType::MulHigh,
        12 => InstructionType::SignedMulHigh,
        13 => InstructionType::MulReciprocal,
        _ => InstructionType::Other,
    }
}

fn is_multiplication(opcode: u8) -> bool {
    matches!(opcode, 3 | 11 | 12 | 13)
}

fn select_source(
    instruction: &mut BuiltInstruction,
    registers: &[RegisterInfo; 8],
    cycle: usize,
    generator: &mut Blake2Generator,
) -> Option<usize> {
    let available = available_sources(registers, cycle);

    let source = forced_add_rs_source(&available, instruction.raw.opcode == 2)
        .or_else(|| select_register(&available, || generator.get_u32()))?;

    if instruction.group_parameter_is_source {
        instruction.group_parameter = source as i64;
    }

    Some(source)
}

fn select_destination(
    instruction: &BuiltInstruction,
    registers: &[RegisterInfo; 8],
    cycle: usize,
    source: Option<usize>,
    allow_chained_mul: bool,
    generator: &mut Blake2Generator,
) -> Option<usize> {
    let available = available_destinations(
        registers,
        cycle,
        source,
        instruction.can_reuse,
        allow_chained_mul,
        instruction.group,
        instruction.group_parameter,
        instruction.raw.opcode == 2,
    );

    select_register(&available, || generator.get_u32())
}

pub fn generate_superscalar(generator: &mut Blake2Generator) -> Result<GeneratedProgram, String> {
    let mut scheduler = Scheduler::new();
    let mut registers = [RegisterInfo::default(); 8];

    let mut instructions = Vec::new();

    let mut cycle = 0usize;
    let mut dependency_cycle = 0usize;
    let mut retire_cycle = 0usize;
    let mut multiplication_count = 0usize;
    let mut throwaways = 0usize;
    let mut ports_saturated = false;

    let mut current: Option<BuiltInstruction> = None;
    let mut macro_index = 0usize;
    let mut decode_cycles = 0usize;

    for decode_cycle in 0..MAX_DECODE_CYCLES {
        if ports_saturated || instructions.len() >= MAX_PROGRAM_SIZE {
            break;
        }

        decode_cycles += 1;

        let previous = current
            .as_ref()
            .map(|instruction| decoder_type(instruction.raw.opcode))
            .unwrap_or(InstructionType::Other);

        let buffer = select_buffer(previous, decode_cycle, multiplication_count, || {
            generator.get_byte()
        });

        let mut slot_index = 0usize;

        while slot_index < buffer.slots.len() {
            let slot_size = buffer.slots[slot_index];
            let top_cycle = cycle;

            let needs_new = match current.as_ref() {
                Some(instruction) => {
                    let info = instruction_info(instruction.raw.opcode).ok_or("Opcode inválido")?;
                    macro_index >= info.ops.len()
                }
                None => true,
            };

            if needs_new {
                if ports_saturated || instructions.len() >= MAX_PROGRAM_SIZE {
                    break;
                }

                current = Some(create_built_instruction(
                    generator,
                    slot_size,
                    buffer.index,
                    slot_index + 1 == buffer.slots.len(),
                )?);

                macro_index = 0;
            }

            let instruction = current.as_mut().ok_or("Sin instrucción")?;

            let info = instruction_info(instruction.raw.opcode).ok_or("Opcode inválido")?;

            let mop = info.ops[macro_index];

            let Some(mut schedule_cycle) =
                scheduler.schedule_mop(mop, cycle, dependency_cycle, false)
            else {
                ports_saturated = true;
                break;
            };

            let mut source = if info.src_op.is_some() {
                Some(instruction.raw.src as usize)
            } else {
                None
            };

            let mut destination = instruction.raw.dst as usize;
            let mut failed = false;

            if info.src_op == Some(macro_index) {
                let mut selected = None;

                for attempt in 0..LOOK_FORWARD {
                    selected = select_source(instruction, &registers, schedule_cycle, generator);

                    if selected.is_some() {
                        break;
                    }

                    schedule_cycle += 1;
                    cycle += 1;
                }

                if let Some(reg) = selected {
                    source = Some(reg);
                    instruction.raw.src = reg as u8;
                } else {
                    failed = true;
                }
            }

            if !failed && info.dst_op == macro_index {
                let mut selected = None;

                for attempt in 0..LOOK_FORWARD {
                    selected = select_destination(
                        instruction,
                        &registers,
                        schedule_cycle,
                        source,
                        throwaways > 0,
                        generator,
                    );

                    if selected.is_some() {
                        break;
                    }

                    schedule_cycle += 1;
                    cycle += 1;
                }

                if let Some(reg) = selected {
                    destination = reg;
                    instruction.raw.dst = reg as u8;
                } else {
                    failed = true;
                }
            }

            if failed {
                if false {
                    eprintln!(
                        "DESCARTE: index={} decode_cycle={} slot={} opcode={} macro={} cycle={} schedule_cycle={} throwaways={}",
                        instructions.len(),
                        decode_cycle,
                        slot_index,
                        instruction.raw.opcode,
                        macro_index,
                        cycle,
                        schedule_cycle,
                        throwaways
                    );
                }

                if throwaways < MAX_THROWAWAYS {
                    throwaways += 1;
                    macro_index = info.ops.len();

                    // El siguiente slot debe conservar el ciclo
                    // base de esta iteración.
                    // RandomX conserva el ciclo avanzado tras el descarte.
                    // También vuelve a intentar el mismo slot.
                    continue;
                }

                current = None;
                break;
            }

            throwaways = 0;

            let Some(committed_cycle) =
                scheduler.schedule_mop(mop, schedule_cycle, schedule_cycle, true)
            else {
                ports_saturated = true;
                break;
            };

            dependency_cycle = committed_cycle + mop.latency;

            if macro_index == info.result_op {
                retire_cycle = dependency_cycle;

                registers[destination].latency = retire_cycle;
                registers[destination].last_op_group = instruction.group;
                registers[destination].last_op_param = instruction.group_parameter;
            }

            macro_index += 1;
            slot_index += 1;

            if committed_cycle >= MAX_DECODE_CYCLES {
                ports_saturated = true;
            }

            cycle = top_cycle;

            if macro_index >= info.ops.len() {
                let mut raw = instruction.raw;

                if info.src_op.is_none() {
                    raw.src = raw.dst;
                }

                if is_multiplication(raw.opcode) {
                    multiplication_count += 1;
                }

                if false {
                    eprintln!(
                        "EMIT: index={} decode_cycle={} slot={} opcode={} dst={} src={} cycle={} retire={} mul_count={}",
                        instructions.len(),
                        decode_cycle,
                        slot_index,
                        raw.opcode,
                        raw.dst,
                        raw.src,
                        cycle,
                        retire_cycle,
                        multiplication_count
                    );
                }

                instructions.push(raw);
            }
        }

        cycle += 1;
    }

    Ok(GeneratedProgram {
        instructions,
        decode_cycles,
        cpu_latency: retire_cycle,
        multiplication_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_deterministic_program() {
        let mut a = Blake2Generator::new(b"test key 000", 0);
        let mut b = Blake2Generator::new(b"test key 000", 0);

        let x = generate_superscalar(&mut a).unwrap();
        let y = generate_superscalar(&mut b).unwrap();

        assert_eq!(x.instructions, y.instructions);
        assert!(!x.instructions.is_empty());
        assert!(x.instructions.len() <= 512);
    }

    #[test]
    fn generated_registers_are_valid() {
        let mut generator = Blake2Generator::new(b"test key 000", 0);
        let program = generate_superscalar(&mut generator).unwrap();

        for instruction in program.instructions {
            assert!(instruction.opcode < 14);
            assert!(instruction.dst < 8);
            assert!(instruction.src < 8);
        }
    }
}

#[cfg(test)]
mod official_generation_tests {
    use super::*;

    #[test]
    fn compare_first_program_with_randomx() {
        let fixture = include_str!("../../tests/vectors/superscalar_multi.txt");

        let mut expected = Vec::new();
        let mut inside_first_program = false;

        for line in fixture.lines() {
            if line.starts_with("PROGRAM 0 ") {
                inside_first_program = true;
                continue;
            }

            if !inside_first_program {
                continue;
            }

            if line.starts_with("PROGRAM 1 ") {
                break;
            }

            if let Some(rest) = line.strip_prefix("INS ") {
                let values: Vec<u32> = rest
                    .split_whitespace()
                    .map(|value| value.parse().unwrap())
                    .collect();

                assert_eq!(values.len(), 5);

                expected.push(RawInstruction {
                    opcode: values[0] as u8,
                    dst: values[1] as u8,
                    src: values[2] as u8,
                    modifier: values[3] as u8,
                    immediate: values[4],
                });
            }
        }

        assert_eq!(
            expected.len(),
            447,
            "El vector oficial no contiene 447 instrucciones"
        );

        let mut generator = Blake2Generator::new(b"test key 000", 0);

        let actual = generate_superscalar(&mut generator).expect("No se pudo generar el programa");

        println!(
            "\nRandomX: {} instrucciones | DEEPHASH: {} instrucciones",
            expected.len(),
            actual.instructions.len()
        );

        let common = expected.len().min(actual.instructions.len());

        for index in 0..common {
            if expected[index] != actual.instructions[index] {
                println!("\nPRIMERA DIFERENCIA: instrucción {index}");
                println!("OFICIAL : {:?}", expected[index]);
                println!("DEEPHASH: {:?}", actual.instructions[index]);

                let start = index.saturating_sub(3);
                let end = (index + 4).min(common);

                for i in start..end {
                    println!(
                        "{i:03} | oficial {:?} | Rust {:?}",
                        expected[i], actual.instructions[i]
                    );
                }

                panic!("El generador todavía no coincide con RandomX");
            }
        }

        assert_eq!(
            actual.instructions.len(),
            expected.len(),
            "Diferente cantidad de instrucciones"
        );

        println!("Las 447 instrucciones coinciden exactamente.");
    }
}

#[cfg(test)]
mod official_ten_generation_tests {
    use super::*;

    #[test]
    fn generates_ten_identical_official_programs() {
        let fixture = include_str!("../../tests/vectors/superscalar_multi.txt");

        let mut expected: Vec<Vec<RawInstruction>> = Vec::new();

        for line in fixture.lines() {
            if line.starts_with("PROGRAM ") {
                expected.push(Vec::new());
            } else if let Some(rest) = line.strip_prefix("INS ") {
                let values: Vec<u32> = rest
                    .split_whitespace()
                    .map(|value| value.parse().unwrap())
                    .collect();

                assert_eq!(values.len(), 5);

                expected.last_mut().unwrap().push(RawInstruction {
                    opcode: values[0] as u8,
                    dst: values[1] as u8,
                    src: values[2] as u8,
                    modifier: values[3] as u8,
                    immediate: values[4],
                });
            }
        }

        assert_eq!(expected.len(), 10);

        let mut generator = Blake2Generator::new(b"test key 000", 0);
        let mut total = 0usize;

        for (index, reference) in expected.iter().enumerate() {
            let actual = generate_superscalar(&mut generator).expect("Error al generar programa");

            println!(
                "Programa {}: oficial={} Rust={}",
                index,
                reference.len(),
                actual.instructions.len()
            );

            for (i, (a, b)) in actual.instructions.iter().zip(reference.iter()).enumerate() {
                assert_eq!(a, b, "Diferencia en programa {}, instrucción {}", index, i);
            }

            assert_eq!(
                actual.instructions.len(),
                reference.len(),
                "Longitud diferente en programa {}",
                index
            );

            total += reference.len();
        }

        assert_eq!(total, 4446);

        println!("VALIDACIÓN COMPLETA: {} instrucciones idénticas", total);
    }
}

/// Calcula el registro de dirección utilizando la latencia ASIC
/// definida por la implementación oficial de RandomX.
pub fn calculate_address_register(instructions: &[RawInstruction]) -> usize {
    let mut latencies = [0usize; 8];

    for instruction in instructions {
        let dst = instruction.dst as usize;
        let src = instruction.src as usize;

        assert!(dst < 8 && src < 8);

        let lat_dst = latencies[dst] + 1;

        let lat_src = if dst != src { latencies[src] + 1 } else { 0 };

        latencies[dst] = lat_dst.max(lat_src);
    }

    let mut address_register = 0usize;
    let mut maximum_latency = 0usize;

    for (index, &latency) in latencies.iter().enumerate() {
        if latency > maximum_latency {
            maximum_latency = latency;
            address_register = index;
        }
    }

    address_register
}

#[cfg(test)]
mod address_register_tests {
    use super::*;

    #[test]
    fn empty_program_uses_register_zero() {
        assert_eq!(calculate_address_register(&[]), 0);
    }

    #[test]
    fn repeated_destination_increases_latency() {
        let instruction = RawInstruction {
            opcode: 3,
            dst: 5,
            src: 5,
            modifier: 0,
            immediate: 0,
        };

        let program = vec![instruction; 10];

        assert_eq!(calculate_address_register(&program), 5);
    }

    #[test]
    fn dependency_propagates_latency() {
        let program = vec![
            RawInstruction {
                opcode: 3,
                dst: 2,
                src: 2,
                modifier: 0,
                immediate: 0,
            },
            RawInstruction {
                opcode: 1,
                dst: 4,
                src: 2,
                modifier: 0,
                immediate: 0,
            },
        ];

        assert_eq!(calculate_address_register(&program), 4);
    }

    #[test]
    fn generated_programs_have_valid_address_registers() {
        let mut generator = Blake2Generator::new(b"test key 000", 0);

        for _ in 0..8 {
            let program = generate_superscalar(&mut generator).unwrap();

            let address = calculate_address_register(&program.instructions);

            assert!(address < 8);
        }
    }
}
