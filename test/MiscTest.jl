module MiscTest

import NaNMath

using Test
using ForwardDiff
using DiffTests
using SparseArrays: sparse
using StaticArrays
using IrrationalConstants
using LinearAlgebra

include(joinpath(dirname(@__FILE__), "utils.jl"))

##########################
# Nested Differentiation #
##########################

# README example #
#----------------#

x = rand(5)

f = x -> sum(sin, x) + prod(tan, x) * sum(sqrt, x)
g = x -> ForwardDiff.gradient(f, x)
j = x -> ForwardDiff.jacobian(g, x)

@test isapprox(ForwardDiff.hessian(f, x), j(x))

# higher-order derivatives #
#--------------------------#

function tensor(f, x)
    n = length(x)
    out = ForwardDiff.jacobian(y -> ForwardDiff.hessian(f, y), x)
    return reshape(out, n, n, n)
end

test_tensor_output = reshape([240.0  -400.0     0.0;
                             -400.0     0.0     0.0;
                                0.0     0.0     0.0;
                             -400.0     0.0     0.0;
                                0.0   480.0  -400.0;
                                0.0  -400.0     0.0;
                                0.0     0.0     0.0;
                                0.0  -400.0     0.0;
                                0.0     0.0     0.0], 3, 3, 3)

@test isapprox(tensor(DiffTests.rosenbrock_1, [0.1, 0.2, 0.3]), test_tensor_output)

test_nested_jacobian_output = [-sin(1)  0.0     0.0;
                               -0.0    -0.0    -0.0;
                               -0.0    -0.0    -0.0;
                                0.0     0.0     0.0;
                               -0.0    -sin(2) -0.0;
                               -0.0    -0.0    -0.0;
                                0.0     0.0     0.0;
                               -0.0    -0.0    -0.0;
                               -0.0    -0.0    -sin(3)]

sin_jacobian = x -> ForwardDiff.jacobian(y -> broadcast(sin, y), x)

@test isapprox(ForwardDiff.jacobian(sin_jacobian, [1., 2., 3.]), test_nested_jacobian_output)

# Issue #59 example #
#-------------------#

x = rand(2)

f = x -> sin(x)/3 * cos(x)/2
df = x -> ForwardDiff.derivative(f, x)
testdf = x -> (((cos(x)^2)/3) - (sin(x)^2)/3) / 2
f2 = x -> df(x[1]) * f(x[2])
testf2 = x -> testdf(x[1]) * f(x[2])

@test isapprox(ForwardDiff.gradient(f2, x), ForwardDiff.gradient(testf2, x))

######################################
# Higher-Dimensional Differentiation #
######################################

x = rand(5, 5)

@test isapprox(ForwardDiff.jacobian(inv, x), -kron(inv(x'), inv(x)))

#########################################
# Differentiation with non-Array inputs #
#########################################

x = rand(5,5)

# Sparse
f = x -> sum(sin, x) + prod(tan, x) * sum(sqrt, x)
gfx = ForwardDiff.gradient(f, x)
@test isapprox(gfx, ForwardDiff.gradient(f, sparse(x)))

# Views
jinvx = ForwardDiff.jacobian(inv, x)
@test isapprox(jinvx, ForwardDiff.jacobian(inv, view(x, 1:5, 1:5)))

########################
# Conversion/Promotion #
########################

# target function returns a literal (Issue #71) #
#-----------------------------------------------#

@test ForwardDiff.derivative(x->zero(x), rand()) == ForwardDiff.derivative(x->1.0, rand())
@test ForwardDiff.gradient(x->zero(x[1]), [rand()]) == ForwardDiff.gradient(x->1.0, [rand()])
@test ForwardDiff.hessian(x->zero(x[1]), [rand()]) == ForwardDiff.hessian(x->1.0, [rand()])
@test ForwardDiff.jacobian(x->[zero(x[1])], [rand()]) == ForwardDiff.jacobian(x->[1.0], [rand()])

# arithmetic element-wise functions #
#-----------------------------------#

N = 4
a = fill(1.0, N)
jac0 = reshape(vcat([[fill(0.0, N*(i-1)); a; fill(0.0, N^2-N*i)] for i = 1:N]...), N^2, N)

for op in (:.-, :.+, :./, :.*)
    @eval begin
        f = x -> [$op(x[1], a); $op(x[2], a); $op(x[3], a); $op(x[4], a)]
        jac = ForwardDiff.jacobian(f, a)
        @test isapprox(jac0, jac)
    end
end

# NaNs #
#------#

@test ForwardDiff.partials(NaNMath.pow(ForwardDiff.Dual(-2.0,1.0),ForwardDiff.Dual(2.0,0.0)),1) == -4.0

# Partials{0} #
#-------------#

x, y = rand(3), rand(3)
h = ForwardDiff.hessian(y -> sum(hypot.(x, y)), y)
@test h[1, 1] ≈ (x[1]^2) / (x[1]^2 + y[1]^2)^(3/2)
@test h[2, 2] ≈ (x[2]^2) / (x[2]^2 + y[2]^2)^(3/2)
@test h[3, 3] ≈ (x[3]^2) / (x[3]^2 + y[3]^2)^(3/2)
let i, j
    for i in 1:3, j in 1:3
        i != j && @test h[i, j] ≈ 0.0
    end
end

# AbstractIrrational numbers #
#----------------------------#
struct TestTag end
intrand(V) = V == Int ? rand(2:10) : rand(V)

for N in (0,3), V in (Int, Float32), I in (Irrational, AbstractIrrational)
    PARTIALS = ForwardDiff.Partials{N,V}(ntuple(n -> intrand(V), N))
    PRIMAL = intrand(V)
    FDNUM = ForwardDiff.Dual{TestTag}(PRIMAL, PARTIALS)
    
    @test promote_rule(typeof(FDNUM), I) == promote_rule(I, typeof(FDNUM))
    # π::Irrational, twoπ::AbstractIrrational
    for IRR in (π, twoπ)
        val_dual, val_irr = promote(FDNUM, IRR)
        @test (val_irr, val_dual) == promote(IRR, FDNUM)
    end
end

########
# misc #
########

# issue 267
@noinline f267(z, x) = x[1]
z267 = ([(1, (2), [(3, (4, 5, [1, 2, (3, (4, 5), [5])]), (5))])])
let z = z267,
    g = x -> f267(z, x),
    h = x -> g(x)
    @test ForwardDiff.hessian(h, [1.]) == fill(0.0, 1, 1)
end

# issue #290
@test ForwardDiff.derivative(x -> rem2pi(x, RoundUp), rand()) == 1
@test ForwardDiff.derivative(x -> rem2pi(x, RoundDown), rand()) == 1

# example from https://github.com/JuliaDiff/DiffRules.jl/pull/98#issuecomment-1574420052
@test only(ForwardDiff.hessian(t -> abs(t[1])^2, [0.0])) == 2

@testset "_lyap_div_zero_diag!!" begin
    # In-place version for `Matrix`
    A = rand(3, 3)
    Acopy = copy(A)
    λ = rand(3)
    B = @inferred(ForwardDiff._lyap_div_zero_diag!!(A, λ))
    @test B === A
    @test iszero(B[diagind(B)])
    no_diag(X) = [X[i] for i in eachindex(X) if !(i in diagind(X))]
    @test no_diag(B) == no_diag(Acopy ./ (λ' .- λ))

    # Immutable static arrays
    A_smatrix = SMatrix{3,3}(Acopy)
    λ_svector = SVector{3}(λ)
    B_smatrix = @inferred(ForwardDiff._lyap_div_zero_diag!!(A_smatrix, λ_svector))
    @test B_smatrix !== A_smatrix
    @test B_smatrix isa SMatrix{3,3}
    @test B_smatrix == B
    λ_mvector = MVector{3}(λ)
    B_smatrix = @inferred(ForwardDiff._lyap_div_zero_diag!!(A_smatrix, λ_mvector))
    @test B_smatrix !== A_smatrix
    @test B_smatrix isa SMatrix{3,3}
    @test B_smatrix == B

    # Mutable static arrays
    A_mmatrix = MMatrix{3,3}(Acopy)
    λ_svector = SVector{3}(λ)
    B_mmatrix = @inferred(ForwardDiff._lyap_div_zero_diag!!(A_mmatrix, λ_svector))
    @test B_mmatrix === A_mmatrix
    @test B_mmatrix == B
    A_mmatrix = MMatrix{3,3}(Acopy)
    λ_mvector = MVector{3}(λ)
    B_mmatrix = @inferred(ForwardDiff._lyap_div_zero_diag!!(A_mmatrix, λ_mvector))
    @test B_mmatrix === A_mmatrix
    @test B_mmatrix == B
end

@testset "matrix products with BLAS" begin
    randdual(V, N, dims...) = ForwardDiff.Dual{TestTag,V,N}[ForwardDiff.Dual{TestTag}(rand(V), ntuple(_ -> rand(V), N)) for _ in CartesianIndices(dims)]
    values_of(X) = eltype(X) <: ForwardDiff.Dual ? ForwardDiff.value.(X) : X
    partials_of(X, i) = eltype(X) <: ForwardDiff.Dual ? ForwardDiff.partials.(X, i) : zero(X)

    function test_mul(C, A, B, α, β)
        C0 = copy(C)
        @test which(mul!, typeof.((C, A, B, α, β))).module === ForwardDiff
        @test mul!(C, A, B, α, β) === C
        # `C` may hold NaNs if `β` is zero
        scaled(X, Y) = iszero(β) ? α * X : α * X + β * Y
        @test ForwardDiff.value.(C) ≈ scaled(values_of(A) * values_of(B), ForwardDiff.value.(C0))
        for i in 1:ForwardDiff.npartials(eltype(C))
            ∂AB = partials_of(A, i) * values_of(B) + values_of(A) * partials_of(B, i)
            @test ForwardDiff.partials.(C, i) ≈ scaled(∂AB, ForwardDiff.partials.(C0, i))
        end
    end

    @testset "N = $N" for N in (0, 2)
        m, k, n = 3, 4, 2
        D(dims...) = randdual(Float64, N, dims...)
        # `N = 0` only differs in how the fields are viewed
        for β in (0.0, 0.5), wrap in (N == 0 ? (false,) : (false, true))
            α = 2.0
            C(dims...) = iszero(β) ? fill(ForwardDiff.Dual{TestTag}(NaN, ntuple(_ -> NaN, N)), dims...) : D(dims...)
            # transposed and adjoint factors
            fA(X) = wrap ? transpose(permutedims(X)) : X
            fB(X) = wrap ? adjoint(permutedims(X)) : X
            test_mul(C(m, n), fA(D(m, k)), fB(rand(k, n)), α, β)
            test_mul(C(m, n), fA(rand(m, k)), fB(D(k, n)), α, β)
            test_mul(C(m, n), fA(D(m, k)), fB(D(k, n)), α, β)
            test_mul(C(m), fA(D(m, k)), rand(k), α, β)
            test_mul(C(m), fB(rand(m, k)), D(k), α, β)
        end
        test_mul(D(m, n), view(rand(m + 1, k), 2:(m + 1), :), D(k, n), true, false)
        test_mul(D(m, n), D(m, 0), D(0, n), true, false)
    end

    A, B = randdual(Float32, 3, 3, 4), randdual(Float32, 3, 4, 2)
    test_mul(randdual(Float32, 3, 3, 2), A, B, true, false)
    @test ForwardDiff.value.(A * B) ≈ ForwardDiff.value.(A) * ForwardDiff.value.(B)

    D2(dims...) = randdual(Float64, 2, dims...)
    @test_throws DimensionMismatch mul!(D2(3, 2), D2(3, 4), rand(5, 2))
    @test_throws DimensionMismatch mul!(D2(2, 2), rand(3, 4), D2(4, 2))
    @test_throws DimensionMismatch mul!(D2(3), rand(3, 4), D2(5))
    A = D2(3, 3)
    @test_throws ArgumentError mul!(A, A, rand(3, 3))
    @test_throws ArgumentError mul!(A, rand(3, 3), transpose(A))

    # `Dual` scalars take the generic path
    A, B, α = D2(3, 4), rand(4, 2), ForwardDiff.Dual{TestTag}(2.0, (1.0, 0.0))
    @test which(mul!, typeof.((D2(3, 2), A, B, α, false))).module === LinearAlgebra
    C = mul!(D2(3, 2), A, B, α, false)
    @test ForwardDiff.value.(C) ≈ 2 * ForwardDiff.value.(A) * B
    @test ForwardDiff.partials.(C, 1) ≈ (ForwardDiff.value.(A) + 2 * ForwardDiff.partials.(A, 1)) * B

    if ForwardDiff.NANSAFE_MODE_ENABLED
        # zero partials times values that are not finite stay zero
        A = ForwardDiff.Dual{TestTag}.([1.0 2.0; 3.0 4.0], 0.0)
        B = [Inf 1.0; 1.0 1.0]
        for (X, Y) in ((A, B), (B, A), (A, ForwardDiff.Dual{TestTag}.(B, 0.0)))
            C = X * Y
            Cg = invoke(mul!, Tuple{AbstractMatrix,AbstractVecOrMat,AbstractVecOrMat,Number,Number}, similar(C), X, Y, true, false)
            @test isequal(ForwardDiff.value.(C), ForwardDiff.value.(Cg))
            @test iszero(ForwardDiff.partials.(C, 1))
        end
    end
end

end # module
