# Independent metadata regression for the v8 mixed R2C fixtures.
#
# The caller runs `verify_sources.jl` first, so every FFTW import below is
# preceded by the pinned source-tree verification.  This test runs the real
# generator once into an owned temporary directory and then reads the
# generated headers and section lengths from disk.  The expected table is
# independent of generate.jl.
using Test

const METADATA_CASES = (
    (
        name = "mixed_r2c_3d_4x3x5_extra2x3_rfft-none-fft",
        shape = [4, 3, 5],
        extra = [2, 3],
        kinds = ["rfft", "none", "fft"],
        selected = [0, 2],
        original_n = 4,
        complex_section = 270,
    ),
    (
        name = "mixed_r2c_4d_2x3x4x5_extra2x3_rfft-none-dht-none",
        shape = [2, 3, 4, 5],
        extra = [2, 3],
        kinds = ["rfft", "none", "dht", "none"],
        selected = [0, 2],
        original_n = 2,
        complex_section = 720,
    ),
    (
        name = "mixed_r2c_4d_2x3x5x4_extra2x3_none-fft-rfft-none",
        shape = [2, 3, 5, 4],
        extra = [2, 3],
        kinds = ["none", "fft", "rfft", "none"],
        selected = [1, 2],
        original_n = 5,
        complex_section = 432,
    ),
)

const NEW_CASES = (
    "r2c_3d_2x3x4_extra2x3_sel1-2",
    "r2c_3d_2x3x4_extra2x3_sel2",
    "r2c_3d_2x3x1_extra2x3_sel2",
    "mixed_r2c_3d_3x2x4_extra2x3_fft-dht-rfft",
    "mixed_r2c_3d_4x3x5_extra2x3_rfft-none-fft",
    "mixed_r2c_4d_2x3x4x5_extra2x3_rfft-none-dht-none",
    "mixed_r2c_4d_2x3x5x4_extra2x3_none-fft-rfft-none",
)

const GENERATOR = abspath(joinpath(@__DIR__, "..", "generate.jl"))

function header_values(lines, field)
    prefix = field * " "
    for line in lines
        line == field && return String[]
        startswith(line, prefix) && return split(line)[2:end]
    end
    error("fixture header is missing $field")
end

function int_header(lines, field)
    return [parse(Int, value) for value in header_values(lines, field)]
end

function parse_sections(lines)
    sections = Dict{String, Tuple{String, Int, Int}}()
    index = 1
    while index <= length(lines)
        line = lines[index]
        if startswith(line, "section ")
            parts = split(line)
            @assert length(parts) == 4 "malformed section header: $line"
            name = parts[2]
            kind = parts[3]
            count = parse(Int, parts[4])
            row = index + 1
            rows = 0
            while row <= length(lines) && lines[row] != "end"
                rows += 1
                row += 1
            end
            @assert row <= length(lines) "section $name has no end marker"
            sections[name] = (kind, count, rows)
            index = row + 1
        else
            index += 1
        end
    end
    return sections
end

const saved_args = copy(ARGS)
const output_directory = mktempdir()
try
    empty!(ARGS)
    push!(ARGS, output_directory)
    @eval module SelectedMetadataGenerator
        include($GENERATOR)
    end
    empty!(ARGS)
    append!(ARGS, saved_args)

    entries = readdir(output_directory)
    files = filter(name -> endswith(name, ".txt"), entries)
    @test length(entries) == 96
    @test length(files) == 96
    @test count(name -> endswith(name, "_f32.txt"), files) == 48
    @test count(name -> endswith(name, "_f64.txt"), files) == 48
    new_files = [
        name * "_" * precision * ".txt"
        for name in NEW_CASES for precision in ("f32", "f64")
    ]
    @test length(new_files) == 14
    file_set = Set(files)
    @test all(in(file_set), new_files)
    @test length(files) - length(new_files) == 82

    # Read every generated fixture, not only the three metadata cases.
    for filename in files
        text = read(joinpath(output_directory, filename), String)
        @test startswith(text, "PENCIL_FFTW_REFERENCE 8\n")
        @test endswith(text, "end\n")
    end

    for expected in METADATA_CASES, precision in ("f32", "f64")
        path = joinpath(
            output_directory,
            expected.name * "_" * precision * ".txt",
        )
        @test isfile(path)
        lines = readlines(path)
        @test only(header_values(lines, "case")) ==
              expected.name * "_" * precision
        @test only(header_values(lines, "kind")) == "mixed_r2c"
        @test only(header_values(lines, "element_kind")) == "real"
        @test only(header_values(lines, "precision")) == precision
        @test int_header(lines, "original_shape") == expected.shape
        @test int_header(lines, "extra_shape") == expected.extra
        @test header_values(lines, "axis_kinds") == expected.kinds
        selected = int_header(lines, "selected_axes")
        @testset "selected_axes $(expected.name) $precision" begin
            @test selected == expected.selected
        end
        @test parse(Int, only(header_values(lines, "original_n"))) ==
              expected.original_n

        # Mixed R2C reduces the RFFT axis, not min(selected_axes); case C's
        # RFFT axis 2 differs from its minimum selected axis 1.
        rfft_dimension = findfirst(==("rfft"), expected.kinds)
        @test rfft_dimension !== nothing
        @test expected.shape[rfft_dimension] == expected.original_n
        complex_shape = copy(expected.shape)
        complex_shape[rfft_dimension] = complex_shape[rfft_dimension] ÷ 2 + 1
        complex_count = prod(complex_shape) * prod(expected.extra)
        @test complex_count == expected.complex_section

        sections = parse_sections(lines)
        input_count = prod(expected.shape) * prod(expected.extra)
        @test Tuple(sections["input"]) == ("real", input_count, input_count)
        @test Tuple(sections["inverse_input"]) ==
              ("complex", expected.complex_section, expected.complex_section)
        @test Tuple(sections["forward_expected"]) ==
              ("complex", expected.complex_section, expected.complex_section)
        @test Tuple(sections["inverse_expected"]) ==
              ("real", input_count, input_count)
        @test Tuple(sections["backward_expected"]) ==
              ("real", input_count, input_count)
    end
finally
    empty!(ARGS)
    append!(ARGS, saved_args)
    rm(output_directory; recursive = true, force = true)
end
