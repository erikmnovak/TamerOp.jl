# Independent consumer for the finite encoding release check.
using Test, TamerOp
import TamerOp.Advanced as A

@testset "Reopened finite encoding identifications" begin
    @test realpath(pathof(TamerOp)) == realpath(joinpath(@__DIR__,"..","..","src","TamerOp.jl"))
    f,g,h,k,chain,coordinates = A.read_identification.(ARGS)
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
    left,right = A.identification_source(h),A.identification_target(h)
    @test A.encoding_requirements(left).target_vertices == 250_000_000_000
    @test A.encoding_requirements(right).target_vertices == 200_000_000_000
    @test A.check_coarsening(left,right;max_regions=1,max_cells=1).valid
    @test A.check_encoding_equivalence(left,right;mode=:pullback,max_regions=1,max_cells=1).valid
    @test A.structure_map(right,(100000,0),(100000,250000)) == [1 1]
    @test A.coordinates(right,(100000,250000),[1,1]) == [0]
    @test !describe(left).materialized && !describe(right).materialized
    @test A.coordinates(k,(1,0),[3,4]) == [11//2]
    @test A.representative(k,(1,0),[11//2]) == [11,0]
    l,r = A.identification_source(chain),A.identification_target(chain)
    @test A.encoding_requirements(l).target_vertices == 200_000_000_000
    @test A.encoding_requirements(r).target_vertices == 4
    @test A.check_coarsening(l,r;max_regions=1,max_cells=1).valid
    @test A.structure_map(r,100000000000,200000000000) == [1 1//2]
    @test !describe(l).materialized && !describe(r).materialized
    e = A.identification_target(coordinates)
    @test A.encoding_requirements(e).serialization.companion_for_coordinates
    @test A.coordinates(e,(1,0),[3,4]) == A.transport(coordinates,(1,0),[11])
end
