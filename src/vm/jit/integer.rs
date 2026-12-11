use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;

use crate::vm::instruction::VmInstruction;
use crate::vm::opcodes::VmOpcode;

fn load_register(builder: &mut FunctionBuilder, registers: Value, index: usize) -> Value {
    builder.ins().load(
        types::I64,
        MemFlagsData::new(),
        registers,
        (index * 8) as i32,
    )
}

fn store_register(builder: &mut FunctionBuilder, registers: Value, index: usize, value: Value) {
    builder
        .ins()
        .store(MemFlagsData::new(), value, registers, (index * 8) as i32);
}

pub fn emit_integer_instruction(
    builder: &mut FunctionBuilder,
    registers: Value,
    instruction: VmInstruction,
    opcode: VmOpcode,
) -> Result<(), String> {
    let dst = instruction.dst as usize % 8;
    let src = instruction.src as usize % 8;

    let destination = load_register(builder, registers, dst);

    let immediate = (instruction.immediate as i32 as i64) as u64;

    let source = if dst == src {
        builder.ins().iconst(types::I64, immediate as i64)
    } else {
        load_register(builder, registers, src)
    };

    let result = match opcode {
        VmOpcode::IaddRs => {
            let source_register = load_register(builder, registers, src);
            let shift = ((instruction.modifier >> 2) & 3) as i64;

            let shifted = builder.ins().ishl_imm(source_register, shift);
            let sum = builder.ins().iadd(destination, shifted);

            if dst == 5 {
                builder.ins().iadd_imm(sum, immediate as i64)
            } else {
                sum
            }
        }

        VmOpcode::IsubR => builder.ins().isub(destination, source),

        VmOpcode::ImulR => builder.ins().imul(destination, source),

        VmOpcode::IxorR => builder.ins().bxor(destination, source),

        VmOpcode::IrorR => {
            let rotation_source = if dst == src {
                builder
                    .ins()
                    .iconst(types::I64, instruction.immediate as i64)
            } else {
                load_register(builder, registers, src)
            };

            builder.ins().rotr(destination, rotation_source)
        }

        VmOpcode::IrolR => {
            let rotation_source = if dst == src {
                builder
                    .ins()
                    .iconst(types::I64, instruction.immediate as i64)
            } else {
                load_register(builder, registers, src)
            };

            builder.ins().rotl(destination, rotation_source)
        }

        VmOpcode::IswapR => {
            if dst != src {
                let source_value = load_register(builder, registers, src);
                store_register(builder, registers, dst, source_value);
                store_register(builder, registers, src, destination);
            }

            return Ok(());
        }

        VmOpcode::ImulhR => {
            let source_register = load_register(builder, registers, src);
            builder.ins().umulhi(destination, source_register)
        }

        VmOpcode::IsmulhR => {
            let source_register = load_register(builder, registers, src);
            builder.ins().smulhi(destination, source_register)
        }

        VmOpcode::ImulRcp => {
            let divisor = instruction.immediate;

            if divisor == 0 || divisor.is_power_of_two() {
                return Ok(());
            }

            let reciprocal = crate::superscalar::reciprocal::randomx_reciprocal(divisor);

            let constant = builder.ins().iconst(types::I64, reciprocal as i64);

            builder.ins().imul(destination, constant)
        }

        VmOpcode::InegR => builder.ins().ineg(destination),

        _ => return Err(format!("Opcode no soportado por JIT entero: {:?}", opcode)),
    };

    store_register(builder, registers, dst, result);

    Ok(())
}
