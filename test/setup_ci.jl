# Public Julia 1.10 / Ubuntu 24.04 x86_64 setup. Run before importing Enzyme.
ENV["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
using Pkg, TOML

VERSION.major == 1 && VERSION.minor == 10 || error("The public native bundle requires Julia 1.10")
Sys.islinux() && Sys.ARCH == :x86_64 || error("The public native bundle requires Linux x86_64")
length(ARGS) == 1 || error("Usage: julia test/setup_ci.jl ENZYME_CHECKOUT")

const enzyme_rev = "0e8cd7b8a8715356187c1fe13138c8fce29083fd"
const pct_rev = "e1198b45970f68eb507df5088696ce49684c7eff"
const enzyme = abspath(only(ARGS))
if !ispath(enzyme)
    run(`git clone --filter=blob:none --no-checkout https://github.com/nsiccha/Enzyme.jl.git $enzyme`)
    run(`git -C $enzyme checkout --detach $enzyme_rev`)
end
readchomp(`git -C $enzyme rev-parse HEAD`) == enzyme_rev || error("Unexpected Enzyme source revision")
# The installer may leave its generated Manifest.toml beside its own project.
isempty(readchomp(`git -C $enzyme status --porcelain --untracked-files=no`)) || error("Tracked Enzyme source must be clean")

Pkg.activate(@__DIR__)
project = Base.active_project()
original = read(project, String)
original_deps = keys(TOML.parse(original)["deps"])
try
    # Julia 1.10 ignores [sources]; select both Enzyme packages together.
    Pkg.develop([
        PackageSpec(path=dirname(@__DIR__)),
        PackageSpec(path=joinpath(enzyme, "lib", "EnzymeCore")),
        PackageSpec(path=enzyme),
    ])
    # PrecompileTools still needs its Julia 1.10 repair. Add LMDB by name
    # to replace the old fork in cached manifests. LMDB 3.0.2 supports CEnum 1.
    Pkg.add([
        PackageSpec(url="https://github.com/nsiccha/PrecompileTools.jl.git", rev=pct_rev),
        PackageSpec(name="LMDB"),
        PackageSpec(name="CompilerCaching"),
        PackageSpec(name="CEnum"),
    ]; preserve=Pkg.PRESERVE_NONE)
    # Keep EnzymeCore explicitly developed while updating: otherwise Pkg 1.10
    # can replace its transitive path with a registered, incompatible release.
    Pkg.update(; preserve=Pkg.PRESERVE_NONE)
    temporary = setdiff(keys(TOML.parsefile(project)["deps"]), original_deps)
    Pkg.rm(collect(temporary))
finally
    write(project, original)
end
Pkg.resolve()
Pkg.instantiate(; allow_autoprecomp=false)

manifest = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))["deps"]
pct = only(manifest["PrecompileTools"])
pct["repo-rev"] == pct_rev || error("Unexpected PrecompileTools source")
println("CI_SOURCE PrecompileTools ", pct["repo-url"], " ", pct_rev)

lmdb = only(manifest["LMDB"])
if any(key -> haskey(lmdb, key), ("repo-url", "repo-rev", "path")) || get(lmdb, "pinned", false)
    error("Expected an unpinned registry release of LMDB, got $lmdb")
end
println("CI_SOURCE LMDB registry ", lmdb["git-tree-sha1"])
for (name, minimum) in ("LMDB" => v"3.0.2", "CompilerCaching" => v"0.6.1",
                        "CEnum" => v"1.0.0", "ObjectFile" => v"0.6.2")
    selected = VersionNumber(only(manifest[name])["version"])
    selected >= minimum || error("$name resolved below the validated current line")
    println("CI_DEPENDENCY ", name, " ", selected)
end
println("CI_SOURCE Enzyme and same-checkout EnzymeCore ", enzyme_rev)
Pkg.status(; mode=Pkg.PKGMODE_MANIFEST)
Pkg.status(; outdated=true, mode=Pkg.PKGMODE_MANIFEST)

# The dependency owns download, integrity checks and machine-local preferences.
# Its canaries and the RD suite run in fresh processes after this returns.
run(`$(Base.julia_cmd()) --startup-file=no $(joinpath(enzyme, "deps", "dogfood-libenzyme", "install.jl")) $(@__DIR__)`)
