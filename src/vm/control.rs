use super::instruction::VmInstruction;
use super::opcodes::{VmOpcode, decode_opcode};
use super::registers::RegisterFile;
use super::scratchpad::Scratchpad;

pub const CONDITION_OFFSET: u32 = 8;
pub const CONDITION_MASK: u64 = 0xff;
pub const STORE_L3_CONDITION: u8 = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmVersion {
    V1,
    V2,
}

pub fn execute_cfround(
    registers: &RegisterFile,
    instruction: VmInstruction,
    rounding_mode: &mut u32,
    version: VmVersion,
) -> Result<(), String> {
    if decode_opcode(instruction.opcode) != VmOpcode::Cfround {
        return Err("Se esperaba CFROUND".into());
    }

    let src = instruction.src as usize % 8;
    let rotation = instruction.immediate & 63;
    let value = registers.r[src].rotate_right(rotation);

    if version == VmVersion::V1 || (value & 60) == 0 {
        *rounding_mode = (value & 3) as u32;
    }

    Ok(())
}

pub fn execute_istore(
    registers: &RegisterFile,
    instruction: VmInstruction,
    scratchpad: &mut Scratchpad,
) -> Result<(), String> {
    if decode_opcode(instruction.opcode) != VmOpcode::Istore {
        return Err("Se esperaba ISTORE".into());
    }

    let dst = instruction.dst as usize % 8;
    let src = instruction.src as usize % 8;

    let mod_mem = instruction.modifier & 3;
    let mod_cond = instruction.modifier >> 4;

    let mask = if mod_cond >= STORE_L3_CONDITION {
        0x1ffff8u64
    } else if mod_mem != 0 {
        0x3ff8u64
    } else {
        0x3fff8u64
    };

    let immediate = instruction.immediate as i32 as i64 as u64;

    let address = registers.r[dst].wrapping_add(immediate) & mask;

    scratchpad.write_u64(address as usize, registers.r[src]);

    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct CompiledBranch {
    pub register: usize,
    pub immediate: u64,
    pub mask: u64,
    pub target: i32,
}

pub fn compile_cbranch(
    instruction: VmInstruction,
    instruction_index: i32,
    register_usage: &mut [i32; 8],
) -> Result<CompiledBranch, String> {
    if decode_opcode(instruction.opcode) != VmOpcode::Cbranch {
        return Err("Se esperaba CBRANCH".into());
    }

    let register = instruction.dst as usize % 8;
    let target = register_usage[register];

    let mod_cond = (instruction.modifier >> 4) as u32;
    let shift = mod_cond + CONDITION_OFFSET;

    let mut immediate = instruction.immediate as i32 as i64 as u64;

    immediate |= 1u64 << shift;

    if shift > 0 {
        immediate &= !(1u64 << (shift - 1));
    }

    let mask = CONDITION_MASK << shift;

    register_usage.fill(instruction_index);

    Ok(CompiledBranch {
        register,
        immediate,
        mask,
        target,
    })
}

pub fn execute_cbranch(registers: &mut RegisterFile, branch: CompiledBranch) -> Option<i32> {
    let register = &mut registers.r[branch.register];

    *register = register.wrapping_add(branch.immediate);

    if (*register & branch.mask) == 0 {
        Some(branch.target)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instruction(opcode: u8, dst: u8, src: u8, modifier: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier,
            immediate,
        }
    }

    #[test]
    fn cfround_v1_changes_rounding() {
        let mut registers = RegisterFile::new();
        registers.r[3] = 2;

        let mut mode = 0;

        execute_cfround(
            &registers,
            instruction(239, 0, 3, 0, 0),
            &mut mode,
            VmVersion::V1,
        )
        .unwrap();

        assert_eq!(mode, 2);
    }

    #[test]
    fn cfround_v2_rejects_nonzero_middle_bits() {
        let mut registers = RegisterFile::new();
        registers.r[3] = 6;

        let mut mode = 1;

        execute_cfround(
            &registers,
            instruction(239, 0, 3, 0, 0),
            &mut mode,
            VmVersion::V2,
        )
        .unwrap();

        assert_eq!(mode, 1);
    }

    #[test]
    fn istore_writes_to_scratchpad() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 64;
        registers.r[1] = 0x123456789abcdef0;

        execute_istore(&registers, instruction(240, 0, 1, 0, 0), &mut scratchpad).unwrap();

        assert_eq!(scratchpad.read_u64(64), 0x123456789abcdef0);
    }

    #[test]
    fn cbranch_compiles_previous_register_usage() {
        let mut usage = [-1; 8];
        usage[2] = 17;

        let branch = compile_cbranch(instruction(214, 2, 0, 0, 0), 30, &mut usage).unwrap();

        assert_eq!(branch.target, 17);
        assert_eq!(usage, [30; 8]);
    }

    #[test]
    fn cbranch_changes_register_before_condition() {
        let mut registers = RegisterFile::new();
        let mut usage = [-1; 8];

        let branch = compile_cbranch(instruction(214, 0, 0, 0, 0), 10, &mut usage).unwrap();

        let result = execute_cbranch(&mut registers, branch);

        assert_eq!(registers.r[0], 1 << CONDITION_OFFSET);
        assert_eq!(result, None);
    }
}
