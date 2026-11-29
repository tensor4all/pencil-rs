# Independent column-major numerical checks for the Julia/FFTW reference.
#
# The expected values below come from direct per-axis DFT, Hartley, RFFT and
# C2R sums written in this file; they do not call the production helpers.  The
# caller runs `verify_sources.jl` before this file, so every FFTW import below
# is preceded by the pinned source-tree verification.  Dimensions follow the
# v8 contract directly: `[spatial..., extra...]` with Rust axis `a` mapped to
# Julia dimension `a + 1` (one-based).
using Test

include(joinpath(@__DIR__, "..", "mixed_reference.jl"))

const ATOL = 1e-10

function max_error(actual, expected)
    size(actual) == size(expected) || return Inf
    return maximum(abs.(actual .- expected))
end

function dft_axis(a, dim; sign = -1)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        j = coordinates[dim] - 1
        value = zero(eltype(a))
        for k in 0:(n - 1)
            coordinates[dim] = k + 1
            value += a[CartesianIndex(Tuple(coordinates))] * cis(sign * 2pi * j * k / n)
        end
        out[index] = value
    end
    return out
end

function inverse_dft_axis(a, dim)
    return dft_axis(a, dim; sign = 1) ./ size(a, dim)
end

function backward_dft_axis(a, dim)
    return dft_axis(a, dim; sign = 1)
end

function hartley_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        value = zero(eltype(a))
        for j in 0:(n - 1)
            coordinates[dim] = j + 1
            value += a[CartesianIndex(Tuple(coordinates))] *
                (cos(2pi * j * k / n) + sin(2pi * j * k / n))
        end
        out[index] = value
    end
    return out
end

function rfft_axis(a, dim)
    n = size(a, dim)
    half = n ÷ 2 + 1
    output_shape = collect(size(a))
    output_shape[dim] = half
    out = Array{ComplexF64}(undef, Tuple(output_shape))
    for index in CartesianIndices(out)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        value = zero(ComplexF64)
        for j in 0:(n - 1)
            coordinates[dim] = j + 1
            value += a[CartesianIndex(Tuple(coordinates))] * cis(-2pi * j * k / n)
        end
        out[index] = value
    end
    return out
end

function c2r_axis(spectrum, dim, real_n)
    half = real_n ÷ 2 + 1
    size(spectrum, dim) == half || error("half-spectrum length mismatch")
    output_shape = collect(size(spectrum))
    output_shape[dim] = real_n
    out = Array{Float64}(undef, Tuple(output_shape))
    last_interior = iseven(real_n) ? half - 2 : half - 1
    for index in CartesianIndices(out)
        coordinates = collect(Tuple(index))
        j = coordinates[dim] - 1
        coordinates[dim] = 1
        value = real(spectrum[CartesianIndex(Tuple(coordinates))])
        for k in 1:last_interior
            coordinates[dim] = k + 1
            value += 2 * real(spectrum[CartesianIndex(Tuple(coordinates))] *
                cis(2pi * j * k / real_n))
        end
        if iseven(real_n)
            coordinates[dim] = half
            value += real(spectrum[CartesianIndex(Tuple(coordinates))]) * (-1)^j
        end
        out[index] = value
    end
    return out
end

# Independent FFTW REDFT10/REDFT01 and RODFT10/RODFT01 sums.  The paired
# transforms satisfy REDFT01(REDFT10(x)) = 2n x and
# RODFT10(RODFT01(x)) = 2n x, so the normalized inverse is the paired raw
# transform divided by 2n.  These helpers apply the same real-linear sum to
# both components of a complex input.
function dctii_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        value = zero(eltype(a))
        for j in 0:(n - 1)
            coordinates[dim] = j + 1
            value += 2 * a[CartesianIndex(Tuple(coordinates))] *
                cos(pi * (j + 0.5) * k / n)
        end
        out[index] = value
    end
    return out
end

function dctiii_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        coordinates[dim] = 1
        value = a[CartesianIndex(Tuple(coordinates))]
        for j in 1:(n - 1)
            coordinates[dim] = j + 1
            value += 2 * a[CartesianIndex(Tuple(coordinates))] *
                cos(pi * j * (k + 0.5) / n)
        end
        out[index] = value
    end
    return out
end

function dstii_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        value = zero(eltype(a))
        for j in 0:(n - 1)
            coordinates[dim] = j + 1
            value += 2 * a[CartesianIndex(Tuple(coordinates))] *
                sin(pi * (j + 0.5) * (k + 1) / n)
        end
        out[index] = value
    end
    return out
end

function dstiii_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        coordinates[dim] = n
        value = (-1)^k * a[CartesianIndex(Tuple(coordinates))]
        for j in 0:(n - 2)
            coordinates[dim] = j + 1
            value += 2 * a[CartesianIndex(Tuple(coordinates))] *
                sin(pi * (j + 1) * (k + 0.5) / n)
        end
        out[index] = value
    end
    return out
end

function cm_complex(shape; seed = 0.0)
    out = Array{ComplexF64}(undef, shape)
    for index in CartesianIndices(out)
        coordinates = Tuple(index)
        real_part = seed + sum((axis + 0.37) * coordinate
                               for (axis, coordinate) in enumerate(coordinates)) +
                    0.13 * prod(coordinates)
        imag_part = -seed / 3 + sum((axis + 0.11) * (coordinate + 1)
                                    for (axis, coordinate) in enumerate(coordinates)) +
                    0.07 * prod(coordinates)
        out[index] = complex(real_part, imag_part)
    end
    return out
end

function cm_real(shape; seed = 0.0)
    out = Array{Float64}(undef, shape)
    for index in CartesianIndices(out)
        coordinates = Tuple(index)
        out[index] = seed + sum((axis + 0.23) * coordinate
                                for (axis, coordinate) in enumerate(coordinates)) +
                     0.31 * prod(coordinates)
    end
    return out
end

function half_spectrum(shape, real_n, dim; seed = 0.0)
    spectrum = cm_complex(shape; seed = seed)
    selectdim(spectrum, dim, 1) .= real.(selectdim(spectrum, dim, 1))
    if iseven(real_n)
        selectdim(spectrum, dim, real_n ÷ 2 + 1) .=
            real.(selectdim(spectrum, dim, real_n ÷ 2 + 1))
    end
    return spectrum
end

# The first RED assertion: a two-point forward DFT must act on CM axis 0
# (Julia dimension 1).  The historical reverse mapper acts on dimension 2,
# so this independent value fails before any format parsing is involved.
let
    input = cm_complex((2, 3); seed = 0.37)
    expected = dft_axis(input, 1)
    actual = mixed_c2c_reference(input, [:fft, :none])
    @test max_error(actual, expected) <= ATOL
end

# A three-point DFT on CM axis 1 (Julia dimension 2) is independent of the
# two-point assertion above and catches a mapping that only fixes axis 0.
let
    input = cm_complex((2, 3); seed = 0.41)
    expected = dft_axis(input, 2)
    actual = mixed_c2c_reference(input, [:none, :fft])
    @test max_error(actual, expected) <= ATOL
end

# The self-paired Hartley transform is a real linear operator; a direct
# Hartley sum checks the value rather than a round trip.  H_n^2 = n I, so a
# tiny independent self-check also pins the normalization used below.
let
    input = cm_complex((2, 3); seed = 0.53)
    expected = hartley_axis(input, 1)
    actual = mixed_c2c_reference(input, [:dht, :none])
    @test max_error(actual, expected) <= ATOL
end

let
    probe = cm_complex((3,); seed = 0.59)
    expected = size(probe, 1) .* probe
    actual = hartley_axis(hartley_axis(probe, 1), 1)
    @test max_error(actual, expected) <= ATOL
end

# Extra planes are trailing CM dimensions: each plane must transform exactly
# like the same plane viewed alone, with no cross-plane offset.
let
    input = cm_complex((2, 3, 2); seed = 0.67)
    actual = mixed_c2c_reference(input, [:fft, :none])
    expected = similar(input)
    for plane in 1:2
        expected[:, :, plane] = dft_axis(input[:, :, plane], 1)
    end
    @test max_error(actual, expected) <= ATOL
end

# RFFT keeps only the DC-through-Nyquist half along the reduced CM axis.
let
    input = cm_real((3, 2); seed = 0.79)
    expected = rfft_axis(input, 1)
    actual = mixed_r2c_reference(input, [:rfft, :none])
    @test max_error(actual, expected) <= ATOL
end

# Independent inverse and raw backward values for odd, even and length-one
# real axes.  DC and (for even lengths) Nyquist are real; interior bins stay
# arbitrary complex, so the whole half-spectrum is exercised.
for (real_n, shape, seed) in ((5, (3, 2), 0.83), (6, (4, 2), 0.89), (1, (1, 2), 0.97))
    spectrum = half_spectrum(shape, real_n, 1; seed = seed)
    expected_inverse = c2r_axis(spectrum, 1, real_n) ./ real_n
    expected_backward = c2r_axis(spectrum, 1, real_n)
    actual_inverse = mixed_r2c_reference(
        spectrum, [:rfft, :none]; inverse = true, real_n = real_n)
    actual_backward = mixed_r2c_reference(
        spectrum, [:rfft, :none]; backward = true, real_n = real_n)
    @test max_error(actual_inverse, expected_inverse) <= ATOL
    @test max_error(actual_backward, expected_backward) <= ATOL
end

# Mixed R2C with an FFT and a DHT on the complex suffix of the RFFT boundary.
# The independent inverse spectrum starts endpoint-valid at the boundary and
# then applies both suffix stages, so a partial suffix implementation fails.
let
    real_n = 4
    input = cm_real((3, 2, 4, 2); seed = 1.07)
    transforms = [:fft, :dht, :rfft]
    expected_forward = dft_axis(hartley_axis(rfft_axis(input, 3), 2), 1)
    actual_forward = mixed_r2c_reference(input, transforms)
    @test max_error(actual_forward, expected_forward) <= ATOL

    spectrum = half_spectrum((3, 2, 3, 2), real_n, 3; seed = 1.19)
    suffix = hartley_axis(dft_axis(spectrum, 1), 2)
    # H_n^2 = n I, so the normalized DHT inverse is the raw Hartley value
    # divided by the transformed length; omitting it is not tolerance drift.
    expected_inverse = c2r_axis(
        inverse_dft_axis(hartley_axis(suffix, 2) ./ size(suffix, 2), 1),
        3,
        real_n,
    ) ./ real_n
    expected_backward = c2r_axis(
        backward_dft_axis(hartley_axis(suffix, 2), 1), 3, real_n)
    actual_inverse = mixed_r2c_reference(
        suffix, transforms; inverse = true, real_n = real_n)
    actual_backward = mixed_r2c_reference(
        suffix, transforms; backward = true, real_n = real_n)
    @test max_error(actual_inverse, expected_inverse) <= ATOL
    @test max_error(actual_backward, expected_backward) <= ATOL
end

# C2C inverse and raw backward use independent inputs and the reverse route:
# DHT then FFT, normalized only for inverse.  DHT inverse divides by its
# length because H_n^2 = n I; backward keeps the raw Hartley value.
let
    input = cm_complex((2, 3); seed = 1.31)
    expected_inverse = inverse_dft_axis(
        hartley_axis(input, 2) ./ size(input, 2), 1)
    expected_backward = backward_dft_axis(hartley_axis(input, 2), 1)
    actual_inverse = mixed_c2c_reference(input, [:fft, :dht]; inverse = true)
    actual_backward = mixed_c2c_reference(input, [:fft, :dht]; backward = true)
    @test max_error(actual_inverse, expected_inverse) <= ATOL
    @test max_error(actual_backward, expected_backward) <= ATOL
end

# DCT-II and its paired DCT-III, checked with the FFTW known sums on a
# complex input whose real and imaginary parts differ.  The normalized
# inverse is DCT-III/2n; raw backward is DCT-III without normalization.
let
    input = cm_complex((2, 3); seed = 1.43)
    expected_forward = dctii_axis(input, 1)
    expected_inverse = dctiii_axis(input, 1) ./ (2 * size(input, 1))
    expected_backward = dctiii_axis(input, 1)
    actual_forward = mixed_c2c_reference(input, [:dctii, :none])
    actual_inverse = mixed_c2c_reference(input, [:dctii, :none]; inverse = true)
    actual_backward = mixed_c2c_reference(input, [:dctii, :none]; backward = true)
    @test max_error(actual_forward, expected_forward) <= ATOL
    @test max_error(actual_inverse, expected_inverse) <= ATOL
    @test max_error(actual_backward, expected_backward) <= ATOL
    @test max_error(real.(actual_forward), dctii_axis(real.(input), 1)) <= ATOL
    @test max_error(imag.(actual_forward), dctii_axis(imag.(input), 1)) <= ATOL
end

# DST-III and its paired DST-II on the second CM axis.  The normalized
# inverse is DST-II/2n; raw backward is DST-II without normalization.
let
    input = cm_complex((2, 3); seed = 1.57)
    expected_forward = dstiii_axis(input, 2)
    expected_inverse = dstii_axis(input, 2) ./ (2 * size(input, 2))
    expected_backward = dstii_axis(input, 2)
    actual_forward = mixed_c2c_reference(input, [:none, :dstiii])
    actual_inverse = mixed_c2c_reference(input, [:none, :dstiii]; inverse = true)
    actual_backward = mixed_c2c_reference(input, [:none, :dstiii]; backward = true)
    @test max_error(actual_forward, expected_forward) <= ATOL
    @test max_error(actual_inverse, expected_inverse) <= ATOL
    @test max_error(actual_backward, expected_backward) <= ATOL
end

# The checker's rank-marker helper must accept the Rust marker contract:
# `world.rank()` is zero-based, so a run with `ranks` processes reports
# exactly `rank=0` through `rank=ranks-1`.  Extract the trusted production
# function from check.sh and run it under Bash as a behavioural contract test;
# fixture paths, marker names and expected fields travel as quoted ARGV data,
# never as shell code.
function marker_contract_definition(check_source)
    lines = readlines(check_source)
    first_line = findfirst(
        line -> occursin(r"^require_rank_markers\(\)\s*\{$", line), lines)
    first_line === nothing && return nothing
    last_line = findnext(line -> occursin(r"^\}$", line), lines, first_line + 1)
    last_line === nothing && return nothing
    return join(lines[first_line:last_line], "\n")
end

function marker_contract_run(definition, log_file, marker, ranks, expected)
    script = definition * "\n" *
        "require_rank_markers \"\$1\" \"\$2\" \"\$3\" \"\$4\"\n"
    errors = IOBuffer()
    ok = success(pipeline(
        `/bin/bash -c $script marker-contract $log_file $marker $ranks $expected`;
        stderr = errors))
    return ok, String(take!(errors))
end

function marker_contract_log(directory, name, marker, marker_ranks, expected)
    path = joinpath(directory, name * ".log")
    lines = ["$marker rank=$rank $expected" for rank in marker_ranks]
    write(path, join(lines, "\n") * (isempty(lines) ? "" : "\n"))
    return path
end

@testset "check.sh rank marker contract" begin
    check_source = normpath(joinpath(@__DIR__, "..", "check.sh"))
    @test isfile(check_source)
    definition = marker_contract_definition(check_source)
    @test !isnothing(definition)
    if !isnothing(definition)
        marker = "PENCIL_FFTW_DIRECTION_REFERENCE_RAN_RANK"
        expected = "fixtures=5 configurations=40"
        mktempdir() do directory
            # The first contract assertion: one rank reports `rank=0`.
            @testset "accepts zero-based ranks for $ranks rank(s)" for ranks in (1, 4, 6)
                log_file = marker_contract_log(
                    directory, "valid-$ranks", marker, 0:(ranks - 1), expected)
                ok, errors = marker_contract_run(
                    definition, log_file, marker, ranks, expected)
                ok || println(errors)
                @test ok
            end

            rejections = [
                ("legacy rank=0 only for 4 ranks", 4, [0], expected, expected),
                ("one-based single rank", 1, [1], expected, expected),
                ("one-based ranks 1..4", 4, 1:4, expected, expected),
                ("missing rank 2 of 4", 4, [0, 1, 3], expected, expected),
                ("duplicate rank 2 of 4", 4, [0, 1, 2, 2], expected, expected),
                ("out-of-range rank 4 of 4", 4, [0, 1, 2, 4], expected, expected),
                ("extra marker for 4 ranks", 4, 0:4, expected, expected),
                ("wrong marker fields for 4 ranks", 4, 0:3,
                 "fixtures=5 configurations=39", expected),
            ]
            @testset "rejects $name" for (name, ranks, marker_ranks, fixture_fields, fields) in rejections
                log_file = marker_contract_log(
                    directory, replace(name, " " => "-"), marker, marker_ranks,
                    fixture_fields)
                ok, errors = marker_contract_run(
                    definition, log_file, marker, ranks, fields)
                ok && println(errors)
                @test !ok
            end
        end
    end
end
