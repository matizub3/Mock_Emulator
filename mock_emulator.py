"""
A small machine emulator with three components:

  * CPU      - classical processor. Owns the operand stack and runs integer
               and float arithmetic, stack manipulation, and branching.
  * QPU      - quantum processor. Owns the qubits: allocation, loss, and
               measurement.
  * Hardware - gate unit. Applies x, xor, qswap and reset to the QPU's qubits.

The Machine routes each instruction to the right component, then applies
the "effects" the component returns (jumps, prints, halts, pushes).

There is no call stack. `call` pushes the return address (the program
counter) onto the operand stack, and `ret` pops it back off. A function
therefore receives its arguments with the return address on top:

    [arg, ret]  -> function body ->  [result, ret]  -> ret

Parameters that are too large to fit in an instruction are pushed onto the
operand stack first, and the op pops them. For example, poly4 takes five
float coefficients plus an input value: 192 bits of parameters that could
never fit in the 32-bit operand field. Instead, poly4 is a bare opcode and
reads everything from the stack.

Integers and floats have separate opcodes (iadd vs fadd, and so on), and
each op checks that its operands have the right type. Integer results wrap
around to 32 bits, like they would on real hardware.

Programs can be written as tuples like ("ipush", 21), or encoded into
64-bit binary instruction words. The Machine decodes binary words as it
fetches them. Each word is laid out as:

    bits 63-56   opcode (8 bits)
    bits 55-32   reserved, must be 0
    bits 31-0    operand (32 bits). The opcode decides how to read it:
                 a signed int32, the raw bits of a float32, or a pair of
                 16-bit qubit indices (bits 31-16 and bits 15-0).
"""

import struct


# ---------------------------------------------------------------------------
# Instruction encoding and decoding
# ---------------------------------------------------------------------------

# name -> (opcode number, operand kind).
# Operand kind is None, "int", "float" or "pair" (two 16-bit qubit indices).
OPCODES = {
    "halt"    : (0x00, None),
    "ipush"   : (0x01, "int"),
    "fpush"   : (0x02, "float"),
    "dup"     : (0x03, None),
    "swap"    : (0x04, None),
    "drop"    : (0x05, None),

    "iadd"    : (0x10, None),
    "isub"    : (0x11, None),
    "imul"    : (0x12, None),

    "fadd"    : (0x20, None),
    "fsub"    : (0x21, None),
    "fmul"    : (0x22, None),
    "fdiv"    : (0x23, None),
    "poly4"   : (0x24, None),

    "itof"    : (0x30, None),
    "ftoi"    : (0x31, None),

    "jz"      : (0x40, "int"),
    "jmp"     : (0x41, "int"),
    "call"    : (0x42, "int"),
    "ret"     : (0x43, None),
    "print"   : (0x44, None),

    "qalloc"  : (0x60, "int"),
    "lose"    : (0x61, "int"),
    "measure" : (0x62, "int"),

    "x"       : (0x70, "int"),
    "xor"     : (0x71, "pair"),
    "qswap"   : (0x72, "pair"),
    "reset"   : (0x73, "int"),
}

# Reverse table for decoding: opcode number -> name
OPCODE_NAMES = {}
for name in OPCODES:
    OPCODE_NAMES[OPCODES[name][0]] = name

OPCODE_SHIFT  = 56
OPERAND_MASK  = 0xFFFFFFFF
INT32_MIN     = -(1 << 31)
INT32_MAX     = (1 << 31) - 1
PAIR_MAX      = 0xFFFF


def float_to_bits(value):
    """Convert a float to the raw bits of its IEEE-754 float32 form.

    Args:
        value (float): The number to convert. An int is also accepted.

    Returns:
        int: The float32 bit pattern as an unsigned 32-bit integer.

    Note:
        The value is rounded to float32 precision, so a number like 0.1
        does not round-trip exactly.
    """

    # Pack as a float32, then read the same 4 bytes back as an unsigned int
    return struct.unpack(">I", struct.pack(">f", value))[0]


def bits_to_float(bits):
    """Convert raw float32 bits back into a float.

    Args:
        bits (int): An unsigned 32-bit integer holding a float32 bit
            pattern. Must satisfy 0 <= bits < 2**32.

    Returns:
        float: The number those bits represent.
    """

    # Pack as an unsigned int, then read the same 4 bytes back as a float32
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def encode_instruction(instr):
    """Pack an instruction tuple into a 64-bit instruction word.

    Args:
        instr (tuple): An instruction such as ("ipush", 21), ("halt",),
            or ("xor", 0, 1). The first element names the opcode; the
            rest are its operands.

    Returns:
        int: The encoded 64-bit instruction word.

    Raises:
        ValueError: If the opcode is unknown, the operand count is wrong,
            an int operand is outside int32, or a qubit index is outside
            0-65535.
    """
    name, *args = instr

    # Ensure that opcode exists
    if name not in OPCODES:
        raise ValueError(f"Cannot encode unknown instruction {name!r}")

    opcode, kind = OPCODES[name]

    # If operand is type None, ensure that no operand value was passed in
    if kind is None:

        if args:
            raise ValueError(f"{name} takes no operand")

        operand_bits = 0

    # If operand is a pair, check both qubit indices and pack them together
    elif kind == "pair":

        if len(args) != 2:
            raise ValueError(f"{name} takes exactly two qubit indices")

        for q in args:
            if type(q) is not int or not 0 <= q <= PAIR_MAX:
                raise ValueError(f"{name} qubit index must be 0-{PAIR_MAX}, got {q!r}")

        # First index in bits 31-16, second in bits 15-0
        operand_bits = (args[0] << 16) | args[1]

    # Otherwise the operand is a single int or float
    else:

        if len(args) != 1:
            raise ValueError(f"{name} takes exactly one operand")

        value = args[0]

        # If operand is Int, check it fits in 32 bits and store it in two's complement
        if kind == "int":

            if type(value) is not int or not INT32_MIN <= value <= INT32_MAX:
                raise ValueError(f"{name} operand must be an int32, got {value!r}")

            operand_bits = value & OPERAND_MASK

        # If operand type is float, store its raw float32 bits
        else:
            operand_bits = float_to_bits(float(value))

    # Shift opcode into the top byte and combine with the operand
    return (opcode << OPCODE_SHIFT) | operand_bits


def decode_instruction(word):
    """Unpack a 64-bit instruction word into an instruction tuple.

    Args:
        word (int): A 64-bit instruction word, normally produced by
            encode_instruction.

    Returns:
        tuple: The instruction, such as ("ipush", 21). Int operands are
        sign-extended and float operands are converted back to floats.

    Raises:
        RuntimeError: If the word is outside 64 bits, has reserved bits
            set, has an unknown opcode, or has a non-empty operand field
            on an opcode that takes no operand.
    """
    # Check the word fits into 64 bits
    if word < 0 or word > 0xFFFFFFFFFFFFFFFF:
        raise RuntimeError(f"Instruction word out of range: {word!r}")

    # Get Opcode
    opcode_mask = 0xFF00000000000000
    opcode = word & opcode_mask
    opcode = opcode >> 56

    # Get reserved bits
    reserved_mask = 0x00FFFFFF00000000
    reserved = word & reserved_mask
    reserved = reserved >> 32

    # Get operand
    operand_mask = 0x00000000FFFFFFFF
    operand = word & operand_mask

    # Check reserved bits are 0
    if reserved != 0:
        raise RuntimeError(f"Reserved bits set in instruction 0x{word:016x}")

    # Ensure that opcode exists
    if opcode not in OPCODE_NAMES:
        raise RuntimeError(f"Invalid opcode 0x{opcode:02x}")

    name = OPCODE_NAMES[opcode]
    kind = OPCODES[name][1]

    # If operand is type None, ensure that no operand value was passed in
    if kind is None:

        if operand != 0:

            raise RuntimeError(f"{name} should have an empty operand field")

        return (name,)

    # If operand is a pair, split it into two 16-bit qubit indices
    if kind == "pair":
        first_mask = 0xFFFF0000
        first = operand & first_mask
        first = first >> 16

        second_mask = 0x0000FFFF
        second = operand & second_mask

        return (name, first, second)

    # If operand type is float, convert it to a float value
    if kind == "float":
        return (name, bits_to_float(operand))

    # If operand is Int, get sign
    sign_mask = 0x80000000
    if operand & sign_mask:
        operand = operand - (1 << 32)

    return (name, operand)


def encode_program(prog):
    """Encode every instruction in a program.

    Args:
        prog (list[tuple]): A list of instruction tuples.

    Returns:
        list[int]: One 64-bit instruction word per instruction, in order.

    Raises:
        ValueError: If any instruction cannot be encoded.
    """
    words = []

    # Iterate through program and create a list of instruction words
    for instr in prog:
        words.append(encode_instruction(instr))

    return words


def program_to_bytes(prog):
    """Encode a program as raw bytes.

    Args:
        prog (list[tuple]): A list of instruction tuples.

    Returns:
        bytes: The encoded program, 8 big-endian bytes per instruction.

    Raises:
        ValueError: If any instruction cannot be encoded.
    """
    out = bytearray()

    # Encode each instruction and append its 8 bytes
    for word in encode_program(prog):
        out += word.to_bytes(8, "big")

    return bytes(out)


def bytes_to_words(data):
    """Split raw program bytes into 64-bit instruction words.

    Args:
        data (bytes): An encoded program, such as the output of
            program_to_bytes.

    Returns:
        list[int]: The 64-bit instruction words, ready to pass to
        Machine.execute.

    Raises:
        RuntimeError: If the length of data is not a multiple of 8.
    """

    # Check if program length is multiple of 8 bytes
    if len(data) % 8 != 0:
        raise RuntimeError("Program length must be a multiple of 8 bytes")

    words = []

    # Read 8 bytes at a time and turn them into one instruction word
    for i in range(0, len(data), 8):
        words.append(int.from_bytes(data[i:i + 8], "big"))

    return words


class CPU:
    """Classical processor: owns the operand stack and runs arithmetic,
    stack manipulation, and branching.

    Every op takes a list of operands and returns a list of effects for
    the Machine to apply. Binary ops pop b first, then a, and push a op b.
    """

    def __init__(self):
        """Create a CPU with an empty operand stack and its opcode table.

        The Machine reads execute_func_map to know which ops the CPU runs.
        """

        # Allocate the operand stack
        self.operand_stack = []

        # Create hash map (op name -> function)
        self.execute_func_map = {
            # Stack
            "ipush" : self.op_ipush,
            "fpush" : self.op_fpush,
            "dup"   : self.op_dup,
            "swap"  : self.op_swap,
            "drop"  : self.op_drop,

            # Integer arithmetic
            "iadd"  : self.op_iadd,
            "isub"  : self.op_isub,
            "imul"  : self.op_imul,

            # Float arithmetic
            "fadd"  : self.op_fadd,
            "fsub"  : self.op_fsub,
            "fmul"  : self.op_fmul,
            "fdiv"  : self.op_fdiv,
            "poly4" : self.op_poly4,

            # Conversion
            "itof"  : self.op_itof,
            "ftoi"  : self.op_ftoi,

            # Control flow and output
            "jz"    : self.op_jz,
            "jmp"   : self.op_jmp,
            "print" : self.op_print,
            "halt"  : self.op_halt,
        }

    # --- Stack helpers ----------------------------------------------------

    def safe_pop(self):
        """Pop the top value off the operand stack.

        Returns:
            The value that was on top of the stack.

        Raises:
            RuntimeError: If the stack is empty.
        """

        # Ensure stack is not empty
        if not self.operand_stack:
            raise RuntimeError("Tried popping from empty stack")

        return self.operand_stack.pop()

    def pop_int(self):
        """Pop the top value off the stack and check that it is an int.

        Returns:
            int: The value that was on top of the stack.

        Raises:
            RuntimeError: If the stack is empty or the value is not an int.
        """
        value = self.safe_pop()

        # Ensure value is an int
        if type(value) is not int:
            raise RuntimeError(f"Expected an int on the stack, got {value!r}")

        return value

    def pop_float(self):
        """Pop the top value off the stack and check that it is a float.

        Returns:
            float: The value that was on top of the stack.

        Raises:
            RuntimeError: If the stack is empty or the value is not a float.
        """
        value = self.safe_pop()

        # Ensure value is a float
        if type(value) is not float:
            raise RuntimeError(f"Expected a float on the stack, got {value!r}")

        return value

    def wrap_int32(self, value):
        """Wrap an int around to a signed 32-bit value, like hardware does.

        Args:
            value (int): Any int, such as the result of an int op.

        Returns:
            int: value wrapped into the range -2**31 to 2**31 - 1. For
            example, 2**31 wraps to -2**31.
        """

        # Keep only the low 32 bits
        value = value & 0xFFFFFFFF

        # If the sign bit is set, make the value negative
        if value & 0x80000000:
            value = value - (1 << 32)

        return value

    # --- Stack ops ----------------------------------------------------------

    def op_ipush(self, arg):
        """Push an int onto the operand stack.

        Stack: [] -> [value]

        Args:
            arg (list): [value], where value is the int to push.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If value is not an int.
        """
        value = arg[0]

        # Ensure value is an int
        if type(value) is not int:
            raise RuntimeError(f"ipush needs an int, got {value!r}")

        self.operand_stack.append(value)

        return []

    def op_fpush(self, arg):
        """Push a float onto the operand stack.

        Stack: [] -> [float(value)]

        Args:
            arg (list): [value], where value is the number to push. An
                int is converted to a float.

        Returns:
            list: An empty list of effects.
        """

        # Convert to float and push
        self.operand_stack.append(float(arg[0]))

        return []

    def op_dup(self, arg):
        """Duplicate the top value of the operand stack.

        Stack: [a] -> [a, a]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack is empty.
        """
        top = self.safe_pop()

        # Push the value back twice
        self.operand_stack.append(top)
        self.operand_stack.append(top)

        return []

    def op_swap(self, arg):
        """Swap the top two values of the operand stack.

        Stack: [a, b] -> [b, a]

        Functions use this to move the return address out of the way of
        their arguments and back on top before ret.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values.
        """

        # Pop b first, then a
        b = self.safe_pop()
        a = self.safe_pop()

        # Push them back in the opposite order
        self.operand_stack.append(b)
        self.operand_stack.append(a)

        return []

    def op_drop(self, arg):
        """Discard the top value of the operand stack.

        Stack: [a] -> []

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack is empty.
        """

        # Pop and discard the top value
        self.safe_pop()

        return []

    # --- Integer ops (pop b first, then a, push a op b) ---------------------

    def op_iadd(self, arg):
        """Add the top two ints on the operand stack.

        Stack: [a, b] -> [a + b], wrapped to 32 bits.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not an int.
        """

        # Pop b first, then a
        b = self.pop_int()
        a = self.pop_int()

        # Wrap the result to 32 bits
        self.operand_stack.append(self.wrap_int32(a + b))

        return []

    def op_isub(self, arg):
        """Subtract the top two ints on the operand stack.

        Stack: [a, b] -> [a - b], wrapped to 32 bits.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not an int.
        """

        # Pop b first, then a
        b = self.pop_int()
        a = self.pop_int()

        # Wrap the result to 32 bits
        self.operand_stack.append(self.wrap_int32(a - b))

        return []

    def op_imul(self, arg):
        """Multiply the top two ints on the operand stack.

        Stack: [a, b] -> [a * b], wrapped to 32 bits.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not an int.
        """

        # Pop b first, then a
        b = self.pop_int()
        a = self.pop_int()

        # Wrap the result to 32 bits
        self.operand_stack.append(self.wrap_int32(a * b))

        return []

    # --- Float ops ----------------------------------------------------------

    def op_fadd(self, arg):
        """Add the top two floats on the operand stack.

        Stack: [a, b] -> [a + b]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not a float.
        """

        # Pop b first, then a
        b = self.pop_float()
        a = self.pop_float()

        self.operand_stack.append(a + b)

        return []

    def op_fsub(self, arg):
        """Subtract the top two floats on the operand stack.

        Stack: [a, b] -> [a - b]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not a float.
        """

        # Pop b first, then a
        b = self.pop_float()
        a = self.pop_float()

        self.operand_stack.append(a - b)

        return []

    def op_fmul(self, arg):
        """Multiply the top two floats on the operand stack.

        Stack: [a, b] -> [a * b]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values or
                either value is not a float.
        """

        # Pop b first, then a
        b = self.pop_float()
        a = self.pop_float()

        self.operand_stack.append(a * b)

        return []

    def op_fdiv(self, arg):
        """Divide the top two floats on the operand stack.

        Stack: [a, b] -> [a / b]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than two values,
                either value is not a float, or b is 0.0.
        """

        # Pop b first, then a
        b = self.pop_float()
        a = self.pop_float()

        # Ensure we are not dividing by zero
        if b == 0.0:
            raise RuntimeError("Float division by zero")

        self.operand_stack.append(a / b)

        return []

    def op_poly4(self, arg):
        """Evaluate a 4th degree polynomial with 5 coefficients at x.

        Stack: [x, c4, c3, c2, c1, c0] ->
               [c4*x**4 + c3*x**3 + c2*x**2 + c1*x + c0]

        The coefficients are pushed from highest degree to lowest, so the
        last parameter, c0, is the constant term.

        This op exists to show how large parameters are handled. Five
        float32 coefficients plus x need 192 bits, far more than the
        32-bit operand field. Instead of storing them in the instruction,
        the program pushes them onto the stack and poly4 pops them, so
        poly4 itself encodes as a bare 8-bit opcode.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack holds fewer than six values or
                any of them is not a float.
        """

        # Pop in reverse push order: c0 first, then c1 up to c4, then x
        c0 = self.pop_float()
        c1 = self.pop_float()
        c2 = self.pop_float()
        c3 = self.pop_float()
        c4 = self.pop_float()
        x = self.pop_float()

        # Evaluate the 4th degree polynomial at x
        result = c4
        result = result * x + c3
        result = result * x + c2
        result = result * x + c1
        result = result * x + c0

        self.operand_stack.append(result)

        return []

    # --- Conversion ---------------------------------------------------------

    def op_itof(self, arg):
        """Convert the int on top of the stack to a float.

        Stack: [n] -> [float(n)]

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack is empty or the top value is not
                an int.
        """

        # Pop an int and push it back as a float
        self.operand_stack.append(float(self.pop_int()))

        return []

    def op_ftoi(self, arg):
        """Convert the float on top of the stack to an int.

        Stack: [x] -> [int(x)], truncating toward zero.

        Args:
            arg (list): Unused.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If the stack is empty or the top value is not
                a float.
        """

        # Pop a float and push it back as an int
        self.operand_stack.append(int(self.pop_float()))

        return []

    # --- Control flow and output ---------------------------------------------

    def op_jz(self, arg):
        """Jump to a target if the int on top of the stack is 0.

        Stack: [cond] -> []. The value is popped whether or not the
        jump is taken.

        Args:
            arg (list): [target], the instruction index to jump to.

        Returns:
            list: [("jmp", target)] if cond is 0, otherwise an empty list.

        Raises:
            RuntimeError: If the stack is empty or the top value is not
                an int.
        """

        # If the condition is 0, tell the Machine to jump
        if self.pop_int() == 0:
            return [("jmp", arg[0])]

        return []

    def op_jmp(self, arg):
        """Jump to a target unconditionally.

        Args:
            arg (list): [target], the instruction index to jump to.

        Returns:
            list: [("jmp", target)]. The Machine sets the program counter
            when it applies the effect.
        """

        # Tell the Machine to jump
        return [("jmp", arg[0])]

    def op_print(self, arg):
        """Pop the top value and send it to the output.

        Stack: [a] -> []

        Args:
            arg (list): Unused.

        Returns:
            list: [("print", a)]. The Machine appends a to its output.

        Raises:
            RuntimeError: If the stack is empty.
        """

        # Pop the value and tell the Machine to print it
        return [("print", self.safe_pop())]

    def op_halt(self, arg):
        """Stop the program.

        Args:
            arg (list): Unused.

        Returns:
            list: [("halt",)].
        """

        # Tell the Machine to stop
        return [("halt",)]

    def execute(self, command):
        """Run one CPU instruction.

        Args:
            command (tuple): An instruction such as ("ipush", 21).

        Returns:
            list: The effects the instruction produced.

        Raises:
            RuntimeError: If the CPU does not run this op, or the op
                itself fails.
        """
        op, *val = command

        # Ensure the CPU runs this op
        if op not in self.execute_func_map:
            raise RuntimeError(f"Unknown CPU command {op!r}")

        func = self.execute_func_map[op]

        return func(val)


class QPU:
    """Quantum processor: owns the qubits and handles allocation, loss,
    and measurement.

    qubits[i] holds the value of qubit i (0 or 1), and lost_status[i] is
    1 if qubit i has been lost.
    """

    def __init__(self):
        """Create a QPU with no qubits and its opcode table."""

        # Allocate qubit state
        self.qubits = []
        self.lost_status = []

        # Create hash map (op name -> function)
        self.execute_func_map = {
            "qalloc"  : self.op_qalloc,
            "lose"    : self.op_lose,
            "measure" : self.op_measure,
        }

    def check_qubit(self, q):
        """Check that a qubit index is valid.

        Args:
            q (int): The qubit index.

        Returns:
            int: q, unchanged.

        Raises:
            RuntimeError: If q is not an int or is not an allocated qubit.
        """

        # Ensure q is an int and an allocated qubit
        if type(q) is not int or not 0 <= q < len(self.qubits):
            raise RuntimeError(f"Qubit index {q!r} out of range")

        return q

    def op_qalloc(self, args):
        """Allocate new qubits, each starting at 0 and not lost.

        New qubits are added after any existing ones.

        Args:
            args (list): [n], the number of qubits to allocate. Must be
                a non-negative int.

        Returns:
            list: An empty list of effects.
        """
        n = args[0]

        # Add n qubits, each starting at 0 and not lost
        for _ in range(n):
            self.qubits.append(0)
            self.lost_status.append(0)

        return []

    def op_lose(self, args):
        """Mark a qubit as lost.

        After this, gates have no effect on the qubit and measuring it
        gives -1.

        Args:
            args (list): [q], the qubit index.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If q is not a valid qubit index.
        """
        q = self.check_qubit(args[0])

        # Mark the qubit as lost
        self.lost_status[q] = 1

        return []

    def op_measure(self, args):
        """Measure a qubit and push the result onto the operand stack.

        Args:
            args (list): [q], the qubit index.

        Returns:
            list: [("ipush", value)], where value is the qubit's value
            (0 or 1), or -1 if the qubit is lost.

        Raises:
            RuntimeError: If q is not a valid qubit index.
        """
        q = self.check_qubit(args[0])

        # If the qubit is lost, measure -1
        if self.lost_status[q] == 1:
            q_value = -1
        else:
            q_value = self.qubits[q]

        # Measurement results are integers, so they go back through ipush
        return [("ipush", q_value)]

    def execute(self, command):
        """Run one QPU instruction.

        Args:
            command (tuple): An instruction such as ("measure", 0).

        Returns:
            list: The effects the instruction produced.

        Raises:
            RuntimeError: If the QPU does not run this op, or the op
                itself fails.
        """
        op, *value = command

        # Ensure the QPU runs this op
        if op not in self.execute_func_map:
            raise RuntimeError(f"Unknown QPU command {op!r}")

        func = self.execute_func_map[op]

        return func(value)


class Hardware:
    """Gate unit that acts on the QPU's qubits.

    A lost qubit is never changed: any gate that touches one does nothing.
    """

    def __init__(self, qpu):
        """Create a Hardware gate unit attached to a QPU.

        Args:
            qpu (QPU): The QPU whose qubits the gates act on.
        """

        # Store the QPU whose qubits the gates act on
        self.qpu = qpu

        # Create hash map (op name -> function)
        self.execute_func_map = {
            "x"     : self.op_x,
            "xor"   : self.op_xor,
            "qswap" : self.op_qswap,
            "reset" : self.op_reset,
        }

    def is_lost(self, q):
        """Check whether a qubit has been lost.

        Args:
            q (int): A valid qubit index.

        Returns:
            bool: True if the qubit is lost, False otherwise.
        """
        return self.qpu.lost_status[q] == 1

    def op_x(self, args):
        """Flip a qubit: 0 -> 1, 1 -> 0.

        Has no effect if the qubit is lost.

        Args:
            args (list): [q], the qubit index.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If q is not a valid qubit index.
        """
        q = self.qpu.check_qubit(args[0])

        # Flip the qubit if it is not lost
        if not self.is_lost(q):
            self.qpu.qubits[q] = self.qpu.qubits[q] ^ 1

        return []

    def op_xor(self, args):
        """Set target = target XOR control.

        Has no effect if either qubit is lost.

        Args:
            args (list): [control, target], two different qubit indices.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If either index is invalid, or control and
                target are the same qubit.
        """
        control = self.qpu.check_qubit(args[0])
        target = self.qpu.check_qubit(args[1])

        # Ensure the two qubits are different
        if control == target:
            raise RuntimeError("xor needs two different qubits")

        # Apply target = target XOR control if neither qubit is lost
        if not self.is_lost(control) and not self.is_lost(target):
            self.qpu.qubits[target] = self.qpu.qubits[target] ^ self.qpu.qubits[control]

        return []

    def op_qswap(self, args):
        """Exchange the values of two qubits.

        Has no effect if either qubit is lost. Named qswap so it does not
        clash with the CPU's stack swap.

        Args:
            args (list): [a, b], two qubit indices.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If either index is invalid.
        """
        a = self.qpu.check_qubit(args[0])
        b = self.qpu.check_qubit(args[1])

        # Exchange the values if neither qubit is lost
        if not self.is_lost(a) and not self.is_lost(b):
            qubits = self.qpu.qubits
            qubits[a], qubits[b] = qubits[b], qubits[a]

        return []

    def op_reset(self, args):
        """Force a qubit back to 0.

        Has no effect if the qubit is lost; a lost qubit stays lost.

        Args:
            args (list): [q], the qubit index.

        Returns:
            list: An empty list of effects.

        Raises:
            RuntimeError: If q is not a valid qubit index.
        """
        q = self.qpu.check_qubit(args[0])

        # Force the qubit back to 0 if it is not lost
        if not self.is_lost(q):
            self.qpu.qubits[q] = 0

        return []

    def execute(self, command):
        """Run one Hardware instruction.

        Args:
            command (tuple): An instruction such as ("xor", 0, 1).

        Returns:
            list: The effects the instruction produced.

        Raises:
            RuntimeError: If the Hardware does not run this op, or the op
                itself fails.
        """
        op, *value = command

        # Ensure the Hardware runs this op
        if op not in self.execute_func_map:
            raise RuntimeError(f"Unknown Hardware command {op!r}")

        func = self.execute_func_map[op]

        return func(value)


class Machine:
    """Runs programs by routing each instruction to the CPU, QPU, or
    Hardware and applying the effects they return.
    """

    def __init__(self):
        """Create a Machine with a CPU, a QPU, and a Hardware unit.

        component_map is built from each component's own opcode table, so
        a new op cannot be forgotten here.

        Raises:
            RuntimeError: If two components define the same op name.
        """

        # Allocate components
        self.cpu = CPU()
        self.qpu = QPU()
        self.hardware = Hardware(self.qpu)

        # Allocate Machine state
        self.program_counter = 0
        self.program_length = 0
        self.output = []
        self.is_running = True

        # Create hash map (op name -> component that runs it), built from
        # the components' own tables so a new op can't be forgotten here
        self.component_map = {}
        for component in (self.cpu, self.qpu, self.hardware):
            for name in component.execute_func_map:

                # Ensure no two components define the same op
                if name in self.component_map:
                    raise RuntimeError(f"Opcode {name!r} is defined by two components")

                self.component_map[name] = component

        # Create hash map (op or effect name -> Machine function)
        self.machine_function = {
            "jmp"   : self.op_jmp,
            "print" : self.op_print,
            "halt"  : self.op_halt,
            "call"  : self.op_call,
            "ret"   : self.op_ret,
        }

    def jump_to(self, target):
        """Set the program counter after checking the target is valid.

        A target equal to the program length means "the end of the
        program", which stops execution.

        Args:
            target (int): The instruction index to jump to.

        Raises:
            RuntimeError: If target is not an int, is negative, or is past
                the end of the program.
        """

        # Ensure target is an int inside the program. Without this check,
        # a negative target would wrap around to the end of the list
        if type(target) is not int or not 0 <= target <= self.program_length:
            raise RuntimeError(f"Jump target {target!r} is outside the program")

        self.program_counter = target

    def op_jmp(self, arg):
        """Set the program counter to a target.

        A target equal to the program length stops execution.

        Args:
            arg (list): [target], the instruction index to jump to.

        Raises:
            RuntimeError: If target is outside the program.
        """
        self.jump_to(arg[0])

    def op_print(self, arg):
        """Append a value to the output.

        Args:
            arg (list): [value], the value to output.
        """
        self.output.append(arg[0])

    def op_halt(self, arg):
        """Stop the machine.

        Args:
            arg (list): Unused.
        """
        self.is_running = False

    def op_call(self, arg):
        """Call a function by pushing the return address and jumping.

        There is no call stack: the return address goes on the operand
        stack. Because the program counter has already moved past the
        call instruction, its current value is the return address.

        Stack: [...] -> [..., return_address]

        Args:
            arg (list): [target], the function's instruction index.

        Raises:
            RuntimeError: If target is outside the program.
        """
        return_address = self.program_counter

        # Jump to the function
        self.jump_to(arg[0])

        # No call stack: push the return address onto the operand stack
        self.cpu.operand_stack.append(return_address)

    def op_ret(self, arg):
        """Return from a function by popping the return address.

        Stack: [..., return_address] -> [...]

        Args:
            arg (list): Unused.

        Raises:
            RuntimeError: If the stack is empty, the top value is not an
                int, or the return address is outside the program.
        """

        # The return address must be on top of the operand stack
        return_address = self.cpu.pop_int()

        self.jump_to(return_address)

    def execute(self, prog):
        """Run a program until it halts or runs past the last instruction.

        Args:
            prog (list): Instruction tuples, 64-bit instruction words, or
                a mix of both. Binary words are decoded as they are
                fetched.

        Returns:
            list: The values the program printed, in order.

        Raises:
            RuntimeError: If an instruction has an invalid opcode, a
                component returns an unknown effect, or any op fails.
        """

        # Store the program length so jump targets can be checked
        self.program_length = len(prog)

        # Iterate through instructions in prog
        while self.program_counter < len(prog) and self.is_running:

            # Fetch, then decode if this is a binary instruction word
            instr = prog[self.program_counter]
            if type(instr) is int:
                instr = decode_instruction(instr)

            command = instr[0]

            # Increment program_counter
            self.program_counter += 1

            # call and ret are handled by the Machine directly
            if command == "call" or command == "ret":
                command, *val = instr
                self.machine_function[command](val)
                continue

            # Ensure some component runs this op
            if command not in self.component_map:
                raise RuntimeError(f"Invalid opcode {command!r}")

            # Map command to CPU, QPU, or Hardware and run it
            component = self.component_map[command]
            effects = component.execute(instr)

            # Each instruction returns a list of effects to apply
            for effect, *updated_val in effects:

                if effect == "ipush":
                    self.cpu.op_ipush(updated_val)

                elif effect in self.machine_function:
                    self.machine_function[effect](updated_val)

                else:
                    raise RuntimeError(f"Unknown effect {effect!r}")

        return self.output


# ---------------------------------------------------------------------------
# Debugging Functions
# ---------------------------------------------------------------------------

def disassemble(words):
    """Build a human-readable listing of a binary program.

    Args:
        words (list[int]): A list of 64-bit instruction words.

    Returns:
        str: One line per instruction showing its address, its hex
        encoding, and the decoded instruction.

    Raises:
        RuntimeError: If any word cannot be decoded.
    """
    lines = []

    # Decode each word and format it as "address  hex  instruction"
    for address, word in enumerate(words):
        lines.append(f"{address:4d}  {word:016x}  {decode_instruction(word)}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def main():
    """Run every test program and check its output.

    Prints a disassembly of one program and "All tests passed" on success.

    Raises:
        AssertionError: If any test fails.
    """

    # 1. Call a function once. The stack inside "double" is [21, ret].
    prog_single = [
        ("ipush", 21),
        ("call", 4),
        ("print",),      # 42
        ("halt",),
        ("swap",),       # 4: double   [ret, n]
        ("dup",),        #             [ret, n, n]
        ("iadd",),       #             [ret, 2n]
        ("swap",),       #             [2n, ret]
        ("ret",),
    ]
    assert Machine().execute(prog_single) == [42]

    # 2. The same function called twice returns to two different places
    prog_twice = [
        ("ipush", 3),
        ("call", 7),
        ("print",),      # 6
        ("ipush", 10),
        ("call", 7),
        ("print",),      # 20
        ("halt",),
        ("swap",),       # 7: double
        ("dup",),
        ("iadd",),
        ("swap",),
        ("ret",),
    ]
    assert Machine().execute(prog_twice) == [6, 20]

    # 3. Recursion works without a call stack: sum(n) = n + sum(n - 1)
    prog_recursive = [
        ("ipush", 4),
        ("call", 4),
        ("print",),      # 10
        ("halt",),
        ("swap",),       # 4: sum      [ret, n]
        ("dup",),        #             [ret, n, n]
        ("jz", 14),      # n == 0 ->   [ret, n]
        ("dup",),        #             [ret, n, n]
        ("ipush", 1),
        ("isub",),       #             [ret, n, n-1]
        ("call", 4),     #             [ret, n, sum(n-1)]
        ("iadd",),       #             [ret, sum(n)]
        ("swap",),       #             [sum(n), ret]
        ("ret",),
        ("swap",),       # 14: base    [0, ret]
        ("ret",),
    ]
    assert Machine().execute(prog_recursive) == [10]

    # 4. Float ops and conversion
    prog_float = [
        ("fpush", 1.5),
        ("fpush", 2.25),
        ("fadd",),
        ("print",),      # 3.75
        ("ipush", 7),
        ("itof",),
        ("fpush", 2.0),
        ("fdiv",),
        ("ftoi",),
        ("print",),      # 3
        ("halt",),
    ]
    assert Machine().execute(prog_float) == [3.75, 3]

    # 4b. Large parameters go on the stack: poly4 reads 6 floats from it
    prog_poly4 = [
        ("fpush", 2.0),  # x
        ("fpush", 1.0),  # c4
        ("fpush", 2.0),  # c3
        ("fpush", 3.0),  # c2
        ("fpush", 4.0),  # c1
        ("fpush", 5.0),  # c0 (constant)
        ("poly4",),      # 1*16 + 2*8 + 3*4 + 4*2 + 5
        ("print",),      # 57.0
        ("halt",),
    ]
    assert Machine().execute(prog_poly4) == [57.0]

    # poly4 itself is a bare opcode: nothing but 8 bits of opcode
    assert encode_instruction(("poly4",)) == 0x2400000000000000

    # Storing the parameters in the instruction instead would not fit,
    # so the encoder rejects it
    try:
        encode_instruction(("poly4", 2.0, 1.0, 2.0, 3.0, 4.0, 5.0))
        raise AssertionError("poly4 parameters should not fit in the instruction")
    except ValueError:
        pass

    # 5. Mixing types is an error: iadd refuses a float
    prog_mixed = [
        ("ipush", 1),
        ("fpush", 2.0),
        ("iadd",),
        ("halt",),
    ]
    try:
        Machine().execute(prog_mixed)
        raise AssertionError("iadd should reject a float")
    except RuntimeError:
        pass

    # 6. QPU: flip a qubit and measure it, then measure a lost qubit
    prog_qpu = [
        ("qalloc", 2),
        ("x", 0),
        ("measure", 0),
        ("print",),      # 1
        ("lose", 1),
        ("x", 1),        # no effect on a lost qubit
        ("measure", 1),
        ("print",),      # -1
        ("halt",),
    ]
    assert Machine().execute(prog_qpu) == [1, -1]

    # 6b. Hardware gates: x, xor, qswap, reset
    prog_hardware = [
        ("qalloc", 3),   # q = [0, 0, 0]
        ("x", 0),        # q = [1, 0, 0]
        ("xor", 0, 1),   # q1 ^= q0      -> [1, 1, 0]
        ("qswap", 1, 2), #               -> [1, 0, 1]
        ("measure", 0),
        ("print",),      # 1
        ("measure", 1),
        ("print",),      # 0
        ("measure", 2),
        ("print",),      # 1
        ("reset", 0),    #               -> [0, 0, 1]
        ("measure", 0),
        ("print",),      # 0
        ("lose", 2),
        ("xor", 2, 1),   # lost control: no effect
        ("measure", 1),
        ("print",),      # 0
        ("halt",),
    ]
    assert Machine().execute(prog_hardware) == [1, 0, 1, 0, 0]

    # 7. Bit layout: opcode in the top byte, operand in the low 32 bits
    assert encode_instruction(("ipush", 21)) == 0x0100000000000015
    assert encode_instruction(("ipush", -1)) == 0x01000000FFFFFFFF
    assert encode_instruction(("fpush", 1.5)) == 0x020000003FC00000
    assert encode_instruction(("halt",)) == 0x0000000000000000
    assert encode_instruction(("xor", 1, 2)) == 0x7100000000010002

    # 8. Every program survives encode -> decode, and runs the same in binary
    all_progs = [
        (prog_single, [42]),
        (prog_twice, [6, 20]),
        (prog_recursive, [10]),
        (prog_float, [3.75, 3]),
        (prog_poly4, [57.0]),
        (prog_qpu, [1, -1]),
        (prog_hardware, [1, 0, 1, 0, 0]),
    ]
    for prog, expected in all_progs:
        words = encode_program(prog)
        decoded = []
        for word in words:
            decoded.append(decode_instruction(word))
        assert decoded == prog
        assert Machine().execute(words) == expected

        # And through raw bytes
        assert Machine().execute(bytes_to_words(program_to_bytes(prog))) == expected

    # 9. Bad binary is rejected at decode time
    bad_words = [
        0xFF00000000000000,      # unknown opcode
        0x0100000100000000,      # reserved bits set
        0x0300000000000001,      # dup with a non-empty operand
    ]
    
    for bad in bad_words:
        try:
            decode_instruction(bad)
            raise AssertionError(f"should reject 0x{bad:016x}")
        except RuntimeError:
            pass

    # 10. Jump targets outside the program are rejected
    bad_jumps = [
        [("jmp", -1), ("halt",)],                  # negative target
        [("jmp", 5), ("halt",)],                   # past the end
        [("ipush", -3), ("ret",)],                 # bad return address
        [("call", 99), ("halt",)],                 # call past the end
    ]

    for prog in bad_jumps:
        try:
            Machine().execute(prog)
            raise AssertionError(f"should reject bad jump in {prog}")
        except RuntimeError:
            pass

    # 11. Int results wrap around to 32 bits
    prog_wrap = [
        ("ipush", 0x7FFFFFFF),
        ("ipush", 1),
        ("iadd",),
        ("print",),      # -2**31
        ("ipush", -0x80000000),
        ("ipush", 1),
        ("isub",),
        ("print",),      # 2**31 - 1
        ("ipush", 0x10000),
        ("ipush", 0x10000),
        ("imul",),
        ("print",),      # 2**32 wraps to 0
        ("halt",),
    ]
    assert Machine().execute(prog_wrap) == [-(2**31), 2**31 - 1, 0]

    print(disassemble(encode_program(prog_single)))
    print("All tests passed")


if __name__ == "__main__":
    main()
