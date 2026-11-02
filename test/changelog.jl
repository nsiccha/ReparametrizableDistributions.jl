@testset "release version" begin
    root = dirname(@__DIR__)
    version = TOML.parsefile(joinpath(root, "Project.toml"))["version"]
    changelog = read(joinpath(root, "CHANGELOG.md"), String)
    @test match(r"(?m)^## ([0-9]+\.[0-9]+\.[0-9]+)", changelog).captures[1] == version
end
