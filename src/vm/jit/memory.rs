use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;

use crate::vm::instruction::VmInstruction;
use crate::vm::opcodes::VmOpcode;
use crate::vm::scratchpad::{SCRATCHPAD_L1_MASK, SCRATCHPAD_L2_MASK, SCRATCHPAD_L3_MASK};

pub fn emit_iadd_m(
    builder: &mut FunctionBuilder,
    registers: Value,
    scratchpad: Value,
    instruction: VmInstruction,
    opcode: VmOpcode,
) -> Result<(), String> {
    if !matches!(
        opcode,
        VmOpcode::IaddM | VmOpcode::IsubM | VmOpcode::IxorM | VmOpcode::ImulM
    ) {
        return Err(format!(
            "Opcode no soportado por JIT de memoria: {:?}",
            opcode
        ));
    }

    let dst = instruction.dst as usize % 8;
    let src = instruction.src as usize % 8;

    let mask = if dst == src {
        SCRATCHPAD_L3_MASK
    } else if instruction.modifier & 3 != 0 {
        SCRATCHPAD_L1_MASK
    } else {
        SCRATCHPAD_L2_MASK
    };

    let displacement = (instruction.immediate as i32 as i64) as u64;

    let base = if dst == src {
        builder.ins().iconst(types::I64, 0)
    } else {
        builder
            .ins()
            .load(types::I64, MemFlagsData::new(), registers, (src * 8) as i32)
    };

    let address = builder.ins().iadd_imm_s(base, displacement as i64);

    let masked = builder.ins().band_imm_u(address, mask as i64);

    let pointer = builder.ins().iadd(scratchpad, masked);

    let value = builder
        .ins()
        .load(types::I64, MemFlagsData::new(), pointer, 0);

    let destination =
        builder
            .ins()
            .load(types::I64, MemFlagsData::new(), registers, (dst * 8) as i32);

    let result = match opcode {
        VmOpcode::IaddM => builder.ins().iadd(destination, value),
        VmOpcode::IsubM => builder.ins().isub(destination, value),
        VmOpcode::IxorM => builder.ins().bxor(destination, value),
        VmOpcode::ImulM => builder.ins().imul(destination, value),
        _ => unreachable!(),
    };

    builder
        .ins()
        .store(MemFlagsData::new(), result, registers, (dst * 8) as i32);

    Ok(())
}
