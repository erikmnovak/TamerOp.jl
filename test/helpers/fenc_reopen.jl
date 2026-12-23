# Independent consumer for the finite encoding release check.
using Test, TamerOp
import TamerOp.Advanced as A

@testset "Reopened finite encoding identifications" begin
    @test realpath(pathof(TamerOp)) == realpath(joinpath(@__DIR__,"..","..","src","TamerOp.jl"))
    f,g,h,k,chain,coordinates,plane = A.read_identification.(ARGS)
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
    x = 150000000001
    @test A.active_generators(chain,x) == [1,2]
    @test A.coordinates(r,x,[3,4]) == [5]
    @test A.representative(chain,x,[5]) == [5,0]
    @test A.basis(r,x) == [1;0;;]
    @test [2 1]*([3,4]-A.representative(r,x,[5])) == [0]
    p,q = A.identification_source(plane),A.identification_target(plane)
    @test A.encoding_requirements(p).target_vertices == 200_000_000_000
    @test A.encoding_requirements(q).target_vertices == 4
    @test A.check_coarsening(p,q;max_regions=1,max_cells=1).valid
    @test A.coordinates(plane,(1,1),[7]) == [7]
    @test !describe(p).materialized && !describe(q).materialized
    e = A.identification_target(coordinates)
    @test A.encoding_requirements(e).serialization.companion_for_coordinates
    @test A.coordinates(e,(1,0),[3,4]) == A.transport(coordinates,(1,0),[11])
end
