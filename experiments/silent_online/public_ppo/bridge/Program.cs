using Mono.Cecil;
using Mono.Cecil.Cil;
using System.Security.Cryptography;

// Add a slot-to-command-index array to PlayerSummary. The command index used
// by the certified engine enumerates occupied slots, skipping empty bottles.
if (Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(args[0]))).ToLowerInvariant()
    != "7408d040c28416331279a84e299b52ff35086d80b4cb9711aefd0f91168d8f20")
    throw new InvalidDataException("Unexpected source host");
if (Path.GetFullPath(args[0]).Equals(Path.GetFullPath(args[1]), StringComparison.OrdinalIgnoreCase))
    throw new ArgumentException("Destination must be a separate assembly");
using var host = AssemblyDefinition.ReadAssembly(args[0]);
using var game = AssemblyDefinition.ReadAssembly(args[2]);
var module = host.MainModule;
var summary = module.Types.Single(t=>t.Name=="RunSimulator").Methods.Single(m=>m.Name=="PlayerSummary");
var player = game.MainModule.Types.Single(t=>t.FullName==summary.Parameters[0].ParameterType.FullName);
var capacity = module.ImportReference(player.Methods.Single(m=>m.Name=="get_MaxPotionCount"));
var atSlot = module.ImportReference(player.Methods.Single(m=>m.Name=="GetPotionAtSlotIndex"));
var set = (MethodReference)summary.Body.Instructions.Select(i=>i.Operand)
    .OfType<MethodReference>().First(m=>m.Name=="set_Item" && m.DeclaringType.FullName==summary.ReturnType.FullName);
var il = summary.Body.GetILProcessor();
VariableDefinition Local(TypeReference type) {
    var v = new VariableDefinition(type);
    summary.Body.Variables.Add(v);
    return v;
}
var dict = Local(summary.ReturnType);
var slots = Local(new ArrayType(module.TypeSystem.Int32));
var i = Local(module.TypeSystem.Int32);
var next = Local(module.TypeSystem.Int32);
summary.Body.InitLocals = true;
var ret = summary.Body.Instructions.Single(ins=>ins.OpCode==OpCodes.Ret);
ret.OpCode = OpCodes.Stloc;
ret.Operand = dict;
il.Emit(OpCodes.Ldarg,summary.Parameters[0]);
il.Emit(OpCodes.Callvirt,capacity);
il.Emit(OpCodes.Newarr,module.TypeSystem.Int32);
il.Emit(OpCodes.Stloc,slots);
var body = il.Create(OpCodes.Ldloc,slots);
var check = il.Create(OpCodes.Ldloc,i);
var empty = il.Create(OpCodes.Ldc_I4_M1);
var store = il.Create(OpCodes.Stelem_I4);
il.Emit(OpCodes.Br,check);
il.Append(body);
il.Emit(OpCodes.Ldloc,i);
il.Emit(OpCodes.Ldarg,summary.Parameters[0]);
il.Emit(OpCodes.Ldloc,i);
il.Emit(OpCodes.Callvirt,atSlot);
il.Emit(OpCodes.Brfalse,empty);
il.Emit(OpCodes.Ldloc,next);
il.Emit(OpCodes.Dup);
il.Emit(OpCodes.Ldc_I4_1);
il.Emit(OpCodes.Add);
il.Emit(OpCodes.Stloc,next);
il.Emit(OpCodes.Br,store);
il.Append(empty);
il.Append(store);
il.Emit(OpCodes.Ldloc,i);
il.Emit(OpCodes.Ldc_I4_1);
il.Emit(OpCodes.Add);
il.Emit(OpCodes.Stloc,i);
il.Append(check);
il.Emit(OpCodes.Ldloc,slots);
il.Emit(OpCodes.Ldlen);
il.Emit(OpCodes.Conv_I4);
il.Emit(OpCodes.Blt,body);
il.Emit(OpCodes.Ldloc,dict);
il.Emit(OpCodes.Ldstr,"potion_slots");
il.Emit(OpCodes.Ldloc,slots);
il.Emit(OpCodes.Callvirt,set);
il.Emit(OpCodes.Ldloc,dict);
il.Emit(OpCodes.Ret);
// The combat exporter uses separate compiled projections for player and enemy
// powers. Read the amount used on the icon only when the power is visible.
var power = game.MainModule.Types.Single(t=>t.Name=="PowerModel");
var visible = module.ImportReference(power.Methods.Single(m=>m.Name=="get_IsVisible"));
var display = module.ImportReference(power.Methods.Single(m=>m.Name=="get_DisplayAmount"));
var powerRows = summary.DeclaringType.NestedTypes.SelectMany(t=>t.Methods)
    .Where(m=>m.Name.Contains("CombatPlayState") && m.ReturnType.FullName==summary.ReturnType.FullName
              && m.Parameters.Count==1 && m.Parameters[0].ParameterType.FullName==power.FullName).ToArray();
if (powerRows.Length != 2) throw new InvalidDataException("Unexpected power exporters");
foreach (var row in powerRows) {
    var emit=row.Body.GetILProcessor();
    var end=row.Body.Instructions.Single(ins=>ins.OpCode==OpCodes.Ret);
    // Keep the original result on the stack throughout.
    end.OpCode=OpCodes.Dup;
    emit.Emit(OpCodes.Ldstr,"visible");
    emit.Emit(OpCodes.Ldarg,row.Parameters[0]);
    emit.Emit(OpCodes.Callvirt,visible);
    emit.Emit(OpCodes.Box,module.TypeSystem.Boolean);
    emit.Emit(OpCodes.Callvirt,set);
    var done=emit.Create(OpCodes.Ret);
    emit.Emit(OpCodes.Ldarg,row.Parameters[0]);
    emit.Emit(OpCodes.Callvirt,visible);
    emit.Emit(OpCodes.Brfalse,done);
    emit.Emit(OpCodes.Dup);
    emit.Emit(OpCodes.Ldstr,"display_amount");
    emit.Emit(OpCodes.Ldarg,row.Parameters[0]);
    emit.Emit(OpCodes.Callvirt,display);
    emit.Emit(OpCodes.Box,module.TypeSystem.Int32);
    emit.Emit(OpCodes.Callvirt,set);
    emit.Append(done);
}
host.Write(args[1]);
