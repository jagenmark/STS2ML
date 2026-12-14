// Compiled only into the private PERF-06 clone. Read-only diagnostics must
// never appear in a training response or a policy observation.
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

internal static class Perf06Audit
{
    static readonly JsonSerializerOptions Opt = new() { IncludeFields = true };
    static string Digest(object? value) =>
        Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(value, Opt)));

    static string State(Rng rng)
    {
        // Do not advance or reload live RNGs, even for one sample.
        var serialized = JsonSerializer.SerializeToUtf8Bytes(rng.ToSerializable(), Opt);
        if (serialized.Length <= 2) throw new InvalidDataException("Missing RNG fields");
        return Convert.ToHexString(SHA256.HashData(serialized));
    }

    internal static Dictionary<string, object?> Inspect(object simulator, object current)
    {
        const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        var run = (RunState)current;
        var actor = run.Players.Single();
        var odds = run.Odds.UnknownMapPoint;
        var hashes = new Dictionary<string, object?>
        {
            ["type"] = "private_audit",
            ["seed"] = Digest(run.Rng.Seed),
            ["run"] = Digest(Enum.GetValues<RunRngType>().Select(k => State(run.Rng.GetRng(k)))),
            ["player"] = Digest(Enum.GetValues<PlayerRngType>().Select(k => State(actor.PlayerRng.GetRng(k)))),
            ["odds"] = Digest(new[] { odds.EliteOdds, odds.MonsterOdds, odds.ShopOdds, odds.TreasureOdds }),
            ["personal_bag"] = Digest(actor.RelicGrabBag.ToSerializable().RelicIdLists
                .OrderBy(x => x.Key).Select(x => new { x.Key, List = x.Value.Select(id => id.ToString()) })),
            ["shared_bag"] = Digest(run.SharedRelicGrabBag.ToSerializable().RelicIdLists
                .OrderBy(x => x.Key).Select(x => new { x.Key, List = x.Value.Select(id => id.ToString()) }))
        };
        if (run.CurrentRoom is CombatRoom room && actor.PlayerCombatState is { } cards)
        {
            var combat = CombatManager.Instance.DebugOnlyGetState()!;
            hashes["monsters"] = Digest(combat.Enemies.Where(e => e.Monster != null)
                .Select(e => new { Id = e.Monster!.Id.ToString(), State = State(e.Monster!.Rng) }));
            var rng = typeof(EncounterModel).GetField("_rng", Hidden)
                ?? throw new MissingFieldException("EncounterModel._rng");
            hashes["encounter"] = Digest(rng.GetValue(room.Encounter) is Rng r ? State(r) : null);
            // PublicPile sorts its argument. Use a singleton at each actual position.
            var pile = simulator.GetType().GetMethod("PublicPile", Hidden)
                ?? throw new MissingMethodException("PublicPile");
            hashes["draw"] = Digest(cards.DrawPile.Cards.Select(card =>
                pile.Invoke(simulator, new object[] { new[] {card} })));
        }
        return hashes;
    }
}
