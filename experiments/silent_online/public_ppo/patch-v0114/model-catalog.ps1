param(
    [Parameter(Mandatory)][string]$Library,
    [Parameter(Mandatory)][string]$Godot,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$lib = (Resolve-Path -LiteralPath $Library).Path
$gamePath = Join-Path $lib 'sts2.dll'
$cecil = Join-Path $repo 'artifacts/tools/sts2-patcher/bin/Debug/net9.0/Mono.Cecil.dll'
Add-Type -LiteralPath $cecil
$context = [System.Runtime.Loader.AssemblyLoadContext]::Default
[void]$context.LoadFromAssemblyPath((Resolve-Path -LiteralPath $Godot).Path)
foreach ($file in Get-ChildItem -LiteralPath $lib -Filter '*.dll') {
    try { [void]$context.LoadFromAssemblyPath($file.FullName) }
    catch [System.IO.FileLoadException] {
        if ($file.Name -ne 'System.IO.Hashing.dll') { throw }
    }
}
$game = $context.LoadFromAssemblyPath($gamePath)
$module = [Mono.Cecil.ModuleDefinition]::ReadModule($gamePath)
$db = $game.GetType('MegaCrit.Sts2.Core.Models.ModelDb', $true)
$getId = $db.GetMethod('GetId', [type[]]@([type]))
$families = @('CardModel', 'MonsterModel', 'RelicModel', 'PowerModel', 'PotionModel', 'EncounterModel', 'EventModel')
$catalog = @{}
$code = @{}

function CodeLines($type) {
    foreach ($method in $type.Methods) {
        if (!$method.HasBody) { continue }
        # Ignore compiler-assigned state-machine suffixes and instruction byte offsets.
        ($method.FullName -replace '__\d+(?=[_/:])','__')
        $positions = @{}
        for ($i = 0; $i -lt $method.Body.Instructions.Count; $i++) {
            $positions[$method.Body.Instructions[$i].Offset] = $i
        }
        foreach ($ins in $method.Body.Instructions) {
            $value = $ins.Operand
            if ($value -is [Mono.Cecil.Cil.Instruction]) { $value = $positions[$value.Offset] }
            elseif ($value -is [Mono.Cecil.Cil.Instruction[]]) {
                $value = ($value | ForEach-Object { $positions[$_.Offset] }) -join ','
            }
            elseif ($value -is [Mono.Cecil.MemberReference]) {
                $value = $value.FullName -replace '__\d+(?=[_/:])','__'
            }
            "$($ins.OpCode) $value"
        }
    }
    foreach ($child in $type.NestedTypes) { CodeLines $child }
}

foreach ($type in $module.Types) {
    if ($type.IsAbstract -or $type.Namespace -notlike 'MegaCrit.Sts2.Core.Models*') { continue }
    $current = $type
    while ($null -ne $current.BaseType) {
        $parent = $current.BaseType
        if ($parent.FullName -eq 'MegaCrit.Sts2.Core.Models.AbstractModel') { break }
        $current = $module.GetType($parent.FullName)
        if ($null -eq $current) { break }
    }
    if ($null -eq $current -or $current.Name -notin $families) { continue }
    $id = $getId.Invoke($null, [object[]]@($game.GetType($type.FullName, $true))).ToString()
    $family = $current.Name.Replace('Model', '').ToUpperInvariant()
    if (!$catalog.ContainsKey($family)) { $catalog[$family] = [Collections.Generic.List[string]]::new() }
    if ($code.ContainsKey($id)) { throw "Duplicate ModelDb ID $id" }
    $catalog[$family].Add($id)
    $methods = (CodeLines $type) -join "`n"
    $code[$id] = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($methods)))
}
foreach ($family in $families) {
    $key = $family.Replace('Model', '').ToUpperInvariant()
    if (!$catalog[$key].Count) { throw "Empty game catalog for $key" }
    $catalog[$key] = @($catalog[$key] | Sort-Object)
}
@{game_sha256 = (Get-FileHash -LiteralPath $gamePath).Hash.ToLowerInvariant(); catalog = $catalog; implementation = $code} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $Output -Encoding utf8
