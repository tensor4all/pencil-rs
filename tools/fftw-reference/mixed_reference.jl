using FFTW

# Small independent oracle for the public mixed-axis plans.  Axes are Rust
# logical axes (zero-based, in ascending order); Julia's dimension is axis + 1.
# `transforms` uses :none, :fft, :rfft, :dcti/:dctii/:dctiii/:dctiv,
# :dsti/:dstii/:dstiii/:dstiv, and :dht.

const _R2R_CODES = Dict(
    :dcti => FFTW.REDFT00,
    :dctii => FFTW.REDFT10,
    :dctiii => FFTW.REDFT01,
    :dctiv => FFTW.REDFT11,
    :dsti => FFTW.RODFT00,
    :dstii => FFTW.RODFT10,
    :dstiii => FFTW.RODFT01,
    :dstiv => FFTW.RODFT11,
)

function _r2r_pair(kind)
    kind in (:dcti, :dctiv, :dsti, :dstiv) && return kind
    kind == :dctii && return :dctiii
    kind == :dctiii && return :dctii
    kind == :dstii && return :dstiii
    kind == :dstiii && return :dstii
    error("unknown R2R kind: $kind")
end

function _r2r_factor(kind, n)
    kind == :dcti && return 2 * (n - 1)
    kind == :dsti && return 2 * (n + 1)
    return 2 * n
end

function _dht_axis(a, dim)
    n = size(a, dim)
    out = similar(a)
    for index in CartesianIndices(a)
        coordinates = collect(Tuple(index))
        k = coordinates[dim] - 1
        value = zero(eltype(a))
        for j in 0:n-1
            coordinates[dim] = j + 1
            value += a[CartesianIndex(Tuple(coordinates))] *
                (cos(2pi * j * k / n) + sin(2pi * j * k / n))
        end
        out[index] = value
    end
    return out
end

function _axis_forward(a, dim, kind; positive=false)
    kind == :none && return a
    if kind == :fft
        plan = positive ?
            FFTW.plan_bfft(a, [dim]; flags=FFTW.ESTIMATE, num_threads=1) :
            FFTW.plan_fft(a, [dim]; flags=FFTW.ESTIMATE, num_threads=1)
        return plan * a
    end
    kind == :dht && return _dht_axis(a, dim)
    code = _R2R_CODES[kind]
    return FFTW.plan_r2r(a, [code], [dim]; flags=FFTW.ESTIMATE, num_threads=1) * a
end

function _axis_reverse(a, dim, kind, backward; positive=false)
    kind == :none && return a
    if kind == :fft
        plan = positive ? FFTW.plan_fft(a, [dim]; flags=FFTW.ESTIMATE, num_threads=1) :
            (backward ? FFTW.plan_bfft(a, [dim]; flags=FFTW.ESTIMATE, num_threads=1) :
                FFTW.plan_ifft(a, [dim]; flags=FFTW.ESTIMATE, num_threads=1))
        raw = plan * a
        return positive && !backward ? raw ./ size(a, dim) : raw
    end
    if kind == :dht
        raw = _dht_axis(a, dim)
        return backward ? raw : raw ./ size(a, dim)
    end
    pair = _r2r_pair(kind)
    code = _R2R_CODES[pair]
    raw = FFTW.plan_r2r(a, [code], [dim]; flags=FFTW.ESTIMATE, num_threads=1) * a
    return backward ? raw : raw ./ _r2r_factor(kind, size(a, dim))
end

function _check_directions(transforms, directions)
    length(directions) == length(transforms) || error("directions rank mismatch")
    for (kind, sign) in zip(transforms, directions)
        sign in (:forward, :backward) || error("invalid direction")
        kind != :fft && sign != :forward && error("non-FFT backward sign")
    end
end

"""Reference C2C mixed transform for a Julia array in direct logical CM order.

Rust logical axis `a` is Julia dimension `a + 1`. Forward execution applies the
nonidentity axes in ascending logical order; inverse and raw backward traverse
the same route backwards.
"""
function mixed_c2c_reference(input, transforms; backward=false, inverse=false, directions=nothing)
    any(==( :rfft), transforms) && error("C2C cannot contain :rfft")
    directions === nothing && (directions = fill(:forward, length(transforms)))
    _check_directions(transforms, directions)
    output = copy(input)
    n = length(transforms)
    if backward || inverse
        for axis in n:-1:1
            positive = directions[axis] == :backward
            output = _axis_reverse(output, axis, transforms[axis], backward; positive=positive)
        end
    else
        for axis in 1:n
            positive = directions[axis] == :backward
            output = _axis_forward(output, axis, transforms[axis]; positive=positive)
        end
    end
    return output
end

"""Reference R2C/C2R mixed transform with one :rfft boundary.

Forward execution runs the RFFT boundary first and then every other
nonidentity axis in ascending logical order. Inverse and raw backward undo the
complex stages in reverse order and run the C2R boundary last. Rust logical
axis `a` is Julia dimension `a + 1`.
"""
function mixed_r2c_reference(input, transforms; backward=false, inverse=false, real_n=nothing, directions=fill(:forward, length(transforms)))
    _check_directions(transforms, directions)
    boundaries = findall(==( :rfft), transforms)
    length(boundaries) == 1 || error("R2C requires exactly one :rfft")
    boundary = only(boundaries)
    (backward || inverse) && real_n === nothing && error("real_n is required for reverse R2C references")
    output = copy(input)
    n = length(transforms)
    if !backward && !inverse
        output = FFTW.plan_rfft(output, [boundary]; flags=FFTW.ESTIMATE, num_threads=1) * output
        for axis in 1:n
            axis == boundary && continue
            output = _axis_forward(output, axis, transforms[axis]; positive=directions[axis] == :backward)
        end
        return output
    end
    for axis in n:-1:1
        axis == boundary && continue
        output = _axis_reverse(output, axis, transforms[axis], backward; positive=directions[axis] == :backward)
    end
    output = backward ?
        FFTW.brfft(copy(output), real_n, [boundary]) :
        FFTW.plan_irfft(output, real_n, [boundary]; flags=FFTW.ESTIMATE, num_threads=1) * output
    return output
end
