$ErrorActionPreference='Stop'
$root = (Resolve-Path "$PSScriptRoot/../../../../artifacts/public-ppo-schema13-v114-fast18b").Path
$hash = (Get-FileHash "$root/lib/sts2.dll").Hash.ToLowerInvariant()
if ($hash -ne '179030d0ea0026883465f6ab9dd6c3f2393871a7e96592ea6d9ec0b505ed40f0') { throw 'Wrong game' }
[void][Reflection.Assembly]::LoadFrom("$root/src/Sts2Headless/bin/Release/net9.0/GodotSharp.dll")
$assembly = [Reflection.Assembly]::LoadFrom("$root/lib/sts2.dll")
$db = [MegaCrit.Sts2.Core.Models.ModelDb]
[MegaCrit.Sts2.Core.TestSupport.TestMode]::IsOn = $true
[MegaCrit.Sts2.Core.Modding.ModManager]::Initialize([MegaCrit.Sts2.Core.Modding.ModManagerFileIo]::new(),$null,$null).GetAwaiter().GetResult()
[MegaCrit.Sts2.Core.Modding.AssemblyInfo]::Init()
foreach ($t in $db::AllAbstractModelSubtypes) { $db::Inject($t) }

# Offline test mode. No simulation, saves, platform services or training host.
function Get-StaticVars($model) {
    $values = [ordered]@{}
    if ($null -eq $model.GetType().GetProperty('DynamicVars')) { return $values }
    foreach ($v in $model.GetType().GetProperty('DynamicVars').GetValue($model).Values) {
        $values.Add($v.Name.ToLowerInvariant(), $v.BaseValue)
    }
    return $values
}
$meta = Get-Content "$root/runtime.json" -Raw | ConvertFrom-Json -AsHashtable
$labels = @{}
$titles = [ordered]@{}
foreach ($family in 'CARD','RELIC','POTION','POWER','EVENT','ENCHANTMENT','AFFLICTION') {
    $file = "localization_eng/" + $family.ToLowerInvariant() + "s.json"
    if ((Get-FileHash "$root/$file").Hash -ne $meta.files[$file]) { throw "Wrong $file" }
    $labels[$family] = Get-Content "$root/$file" -Raw | ConvertFrom-Json -AsHashtable
    foreach ($k in $labels[$family].Keys) {
        if ($k -match '^(\w+)\.title$') { $titles["$family."+$Matches[1]] = $labels[$family][$k] }
    }
}
$rows = [ordered]@{}
$idGetter = [MegaCrit.Sts2.Core.Models.AbstractModel].GetProperty('Id')
foreach ($model in $db::All) {
    $key = $idGetter.GetValue($model).ToString()
    $family = $key.Split('.')[0]
    if ($family -notin 'CARD','POTION','POWER','RELIC','MONSTER','EVENT','ENCOUNTER','AFFLICTION','ENCHANTMENT','ORB') { continue }
    $row = [ordered]@{}
    if ($key -eq 'POWER.MOCK_SCALE_IN_MULTIPLAYER_POWER') {
        $rows.Add($key,@{mock=$true})
        continue
    }
    if ($family -eq 'CARD') {
        $card = $model.ToMutable()
        $row.type = $card.Type.ToString()
        $row.rarity = $card.Rarity.ToString()
        $row.target = $card.TargetType.ToString()
        $row.max = $card.MaxUpgradeLevel
        $row.variants = @(for ($i=0; $i -le [Math]::Min(7,$row.max); $i++) {
            if ($i) { $card.UpgradeInternal(); $card.FinalizeUpgradeInternal() }
            [ordered]@{cost=$card.EnergyCost.GetResolved(); x=$card.EnergyCost.CostsX
                       keywords=@($card.Keywords | ForEach-Object { $_.ToString() } | Sort-Object)
                       stats=Get-StaticVars $card}
        })
    } elseif ($family -in 'POTION','RELIC','POWER','ENCHANTMENT','AFFLICTION') {
        try { $row.stats = Get-StaticVars $model }
        catch {
            # Title StringVars require a running localization manager. Numeric
            # siblings below are from CanonicalVars in the matching model code.
            $row.stats = switch ($key) {
                'POWER.GALVANIC_POWER' { @{} }
                'POWER.VITAL_SPARK_POWER' { @{} }
                'RELIC.PAELS_CLAW' { @{cards=3} }
                'RELIC.PAELS_GROWTH' { @{} }
                'RELIC.ROYAL_STAMP' { @{cards=1} }
                default { throw }
            }
        }
        if ($family -eq 'POWER') {
            $row.stack = $model.GetType().GetProperty('StackType').GetValue($model).ToString()
            $row.type = $model.GetType().GetProperty('Type').GetValue($model).ToString()
        }
        if ($family -eq 'POTION') { $row.target = $model.TargetType.ToString() }
        $row.hooks = @($model.GetType().GetMethods('Public,Instance,DeclaredOnly').Name |
            Where-Object { $_ -match '^(Before|After|Modify|Should)' } | Sort-Object -Unique)
    }
    if ($labels.ContainsKey($family)) {
        $text = $labels[$family][$key.Split('.')[1]+'.description']
        if ($text) {
            # Public mechanism mentions, not predictions of resolved effects.
            $row.mentions = @(foreach ($word in 'draw','discard','scry','shiv','poison','weak','vulnerable','artifact','intangible','buffer','strength','dexterity','energy','next turn','free','replay','burst','heal','each','whenever','turn','combat','lose','gain','apply','all enemies','random','block','damage','exhaust','retain') {
                if ($text -match ("\b" + $word + "s?\b")) { $word }
            })
        }
    }
    $rows.Add($key,$row)
}
if ($rows.Count -lt 1500) { throw 'Incomplete model registry' }
$inspect = "$PSScriptRoot/../../../../artifacts/v114-parity-inspect/MegaCrit.Sts2.Core.Models"
$moves = Get-ChildItem "$inspect.Monsters" -Filter '*.cs' | Select-String 'new MoveState\("(\w+)"' -AllMatches |
    ForEach-Object { foreach ($match in $_.Matches) { $match.Groups[1].Value } } | Sort-Object -Unique
$eventVars = Get-ChildItem "$inspect.Events" -Filter '*.cs' | Select-String 'new \w*Var\("(\w+)"|\.Add\("(\w+)"' -AllMatches |
    ForEach-Object { foreach ($match in $_.Matches) { ($match.Groups[1].Value+$match.Groups[2].Value).ToLowerInvariant() } } | Sort-Object -Unique
[ordered]@{game=$hash; models=$rows; titles=$titles; moves=$moves; event_vars=$eventVars} | ConvertTo-Json -Depth 10 -Compress |
    Set-Content -Encoding utf8 "$PSScriptRoot/catalog.json"
