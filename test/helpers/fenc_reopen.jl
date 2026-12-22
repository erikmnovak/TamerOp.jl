# Independent consumer for the finite encoding release check.
using Test, TamerOp
import TamerOp.Advanced as A

@testset "Reopened finite encoding identifications" begin
    @test realpath(pathof(TamerOp)) == realpath(joinpath(@__DIR__,"..","..","src","TamerOp.jl"))
    f,g = A.read_identification.(ARGS)
    @test A.check_identification(f).valid
    @test length(describe(f).steps)==2
    @test A.identification_matrix(f,2)*[2;;] == A.identification_matrix(f,1)
    @test A.transport(inv(f),1,A.transport(f,1,[11])) == [11]
    @test A.check_identification(g).valid
    a,b = A.identification_source(g),A.identification_target(g)
    @test A.encoding_requirements(a).target_vertices == 200_000_000_000
    @test A.structure_map(b,(1,0),(1,1)) == [1 1]
    @test A.check_coarsening(a,b).valid
    @test !describe(a).materialized && !describe(b).materialized
end
