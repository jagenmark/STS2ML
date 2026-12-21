// Fused common combat path. Retain the checked host encoder and the existing
// cold leaf builders. The only cross-frame state belongs to this FastRows.
namespace combat_board {
#define KEY(name) ([] { static Obj s = PyUnicode_InternFromString(#name); return s; }())
Obj find(Obj dict, Obj key) {
    check(PyDict_Check(dict));
    Obj v = PyDict_GetItemWithError(dict,key);
    check(v || !PyErr_Occurred());
    return v;
}
Obj field(Obj dict, Obj key) {
    Obj x = find(dict,key);
    return x ? x : Py_None;
}
bool truth(Obj obj) {
    int yes = PyObject_IsTrue(obj);
    check(yes >= 0);
    return yes;
}
Obj collection(Obj dict, Obj key) {
    Obj v = field(dict,key);
    return truth(v) ? Py_NewRef(v) : PyTuple_New(0);
}
void append(Obj board, Obj row) { check(PyList_Append(board,row) == 0); }
void extend(Obj board, Obj rows) {
    auto n = PyList_GET_SIZE(board);
    check(PyList_SetSlice(board,n,n,rows) == 0);
}
void save(Obj cache, Obj key, Obj value) {
    if (PyDict_Size(cache) >= 8192) PyDict_Clear(cache);
    check(PyDict_SetItem(cache,key,value)==0);
}

// A previously checked context template contains the enum tags, children
// and fixed fields. Rebuild the sparse primary page in manifest order.
Obj context_row(Obj fast, Obj state, Obj source, Obj spec, Obj records, Obj encode) {
    auto fallback = [&]() {
        Ref builder(ATTR(fast,context));
        Ref value(PyObject_CallFunctionObjArgs(builder.x,state,state,source,nullptr));
        return Py_NewRef(at(value,0));
    };
    if (truth(source) || find(state,KEY(map_boss)) || find(state,KEY(event_id)) ||
        find(state,KEY(subset_progress)) || find(state,KEY(card_selection))) return fallback();
    Ref encoded(PyObject_CallOneArg(encode,field(state,KEY(context))));
    Ref key(PyTuple_Pack(3,KEY(ctx),encoded.x,field(state,KEY(act_name))));
    Obj base = find(records,key);
    if (!base) return fallback();
    Ref live(ATTR(base,live)), pairs(ATTR(live.x,pairs)), tags(ATTR(base,tags)), children(ATTR(base,children));
    Obj names = at(spec,0);
    Obj values[40]{};
    auto n = size(names);
    check(n <= 40);
    for (Py_ssize_t j=0; j<size(pairs); ++j) {
        Obj pair = at(pairs,j);
        long i = integer(at(pair,0));
        check(i >= 0 && i < n);
        values[i] = at(pair,1);
    }
    int count = 0, mask = 16;
    for (int i=0; i<n; ++i) {
        Obj name = at(names,i), x = field(state,name);
        if (x != Py_None) values[i] = x;
        if (!values[i]) {
            if (is(name,"play_pile_count") && find(state,KEY(play_pile))) return fallback();
            continue;
        }
        if (!PyLong_CheckExact(values[i]) && !PyBool_Check(values[i])) return fallback();
        if (is(name,"energy")) mask = !truth(values[i]);
        ++count;
    }
    Ref out(PyTuple_New(count));
    int j=0;
    for (int i=0; i<n; ++i) if (values[i]) {
        Ref v(PyNumber_Long(values[i]));
        Obj pair = Py_BuildValue("(iO)",i,v.x);
        check(pair);
        PyTuple_SET_ITEM(out.x,j++,pair);
    }
    Ref flags(PyLong_FromLong(mask));
    Ref sparse(PyObject_CallFunctionObjArgs(at(spec,5),at(spec,1),out.x,flags.x,nullptr));
    return PyObject_CallFunctionObjArgs(at(spec,4),KEY(context),tags.x,sparse.x,Py_None,children.x,nullptr);
}

void enemies(Obj fast, Obj state, Obj spec, Obj records, Obj encode, Obj board, Obj refs) {
    Ref raw(collection(state,KEY(enemies))), seq(PySequence_Fast(raw,"Expected public enemies"));
    for (Py_ssize_t i=0; i<PySequence_Fast_GET_SIZE(seq.x); ++i) {
        Obj enemy = PySequence_Fast_GET_ITEM(seq.x,i);
        Ref encoded(PyObject_CallOneArg(encode,enemy)), key(PyTuple_Pack(2,KEY(enemy),encoded.x));
        Obj row = find(records,key);
        if (!row) {
            Ref build(ATTR(fast,enemy_template)), made(PyObject_CallOneArg(build,enemy));
            save(records,key,made);
            row = made;
        }
        // The index resolver can re-enter Python before the board owns this row.
        Ref owner(Py_NewRef(row)), live(ATTR(row,live)), pairs(ATTR(live.x,pairs));
        bool seen = false;
        for (Py_ssize_t j=0; j<size(pairs); ++j) {
            Obj pair = at(pairs,j);
            if (!equal(at(pair,0),at(spec,2))) continue;
            seen = true;
            if (truth(at(pair,1))) {
                Ref offset(PyLong_FromSsize_t(i)), id(PyObject_CallFunctionObjArgs(at(spec,9),enemy,offset.x,nullptr));
                Ref addr(PyTuple_Pack(2,KEY(enemy),id.x)), pos(PyLong_FromSsize_t(PyList_GET_SIZE(board)));
                check(PyDict_Contains(refs,addr)==0,"Duplicate local address");
                check(PyDict_SetItem(refs,addr,pos)==0);
            }
            break;
        }
        check(seen,"Missing targetable field");
        append(board,row);
    }
}

void inventory(Obj player, Obj spec, Obj records, Obj encode, Obj board, Obj refs, Obj addresses, Obj get) {
    // Potion previews depend on enemy addresses. Inactive enemies also move
    // the first inventory position, even though they have no target address.
    Ref raw(PyTuple_Pack(3,field(player,KEY(potion_slots)),field(player,KEY(potions)),field(player,KEY(relics))));
    Ref encoded(PyObject_CallOneArg(encode,raw)), offset(PyLong_FromSsize_t(PyList_GET_SIZE(board)));
    Ref key(PyTuple_Pack(4,KEY(combat_inventory),addresses,offset.x,encoded.x));
    Obj cached = find(records,key);
    if (!cached) {
        Ref value(PyObject_CallFunctionObjArgs(at(spec,7),player,refs,get,offset.x,nullptr));
        save(records,key,value);
        cached = value;
    }
    extend(board,at(cached,0));
    check(PyDict_Update(refs,at(cached,1)) == 0);
}

struct Piles {
    Obj records, encode, addresses, refs, build, insert;
    Ref memo, counts, counted;
    Piles(Obj fast, Obj table, Obj codec, Obj targets, Obj local, Obj get, Obj add)
        : records(table), encode(codec), addresses(targets), refs(local), build(get), insert(add),
          memo(ATTR(fast,cards)), counts(ATTR(fast,counts)), counted(ATTR(fast,counted)) {
        check(PyDict_Check(memo.x) && PyDict_Check(counts.x) && PyDict_Check(counted.x));
    }
    Obj batch(Obj raw, Obj role, Obj board) {
        if (PyDict_Size(memo)>=128 || PyDict_Size(counted)>=2048) {
            PyDict_Clear(memo);
            PyDict_Clear(counted);
            PyDict_Clear(counts);
        }
        Ref key(PyTuple_Pack(2,role,addresses));
        Obj items = find(memo,key);
        if (!items) {
            Ref fresh(PyDict_New());
            check(PyDict_SetItem(memo,key,fresh)==0);
            items = fresh;
        }
        check(PyDict_Check(items));
        if (PyDict_Size(items)>=512) PyDict_Clear(items);
        Ref args(PyTuple_Pack(10,raw,role,refs,encode,build,items,counts.x,counted.x,insert,board));
        return cards(nullptr,args);
    }
    Obj pile(Obj raw, Obj role) {
        Ref encoded(PyObject_CallOneArg(encode,raw));
        Ref key(PyTuple_Pack(4,KEY(pile),role,addresses,encoded.x));
        if (Obj cached=find(records,key)) return Py_NewRef(cached);
        Ref value(batch(raw,role,Py_None));
        save(records,key,value);
        return Py_NewRef(value.x);
    }
};

Obj run(Obj fast, Obj state, Obj actions, Obj source, Obj spec) {
    Ref records(ATTR(fast,records)), encode(ATTR(fast,encode));
    Ref board(PyList_New(0)), refs(PyDict_New());
    Ref context(context_row(fast,state,source,spec,records,encode));
    append(board,context);
    enemies(fast,state,spec,records,encode,board,refs);
    Ref projectors(ATTR(fast,projectors)), builders(PyObject_CallOneArg(projectors,refs));
    Obj get = at(builders,0);
    Ref addresses(ATTR(fast,addresses));
    Obj player = field(state,KEY(player));
    Ref deck(collection(player,KEY(deck)));
    auto n = PyObject_Length(deck);
    check(n>=0);
    Ref length(PyLong_FromSsize_t(n));
    Ref player_row(PyObject_CallFunctionObjArgs(at(spec,8),fast,player,field(state,KEY(player_powers)),length.x,nullptr));
    append(board,player_row);
    inventory(player,spec,records,encode,board,refs,addresses,get);
    Piles piles(fast,records,encode,addresses,refs,get,at(spec,6));
    Ref items(piles.pile(deck,KEY(deck_pool_item)));
    Ref pool(ATTR(fast,pool)), pooled(PyObject_CallFunctionObjArgs(pool.x,items.x,length.x,nullptr));
    append(board,pooled);
    Ref hand(collection(state,KEY(hand))), added(piles.batch(hand,KEY(hand),board));
    Obj roles = at(spec,3);
    for (Py_ssize_t i=0; i<size(roles); ++i) {
        Obj role = at(roles,i);
        Ref raw(collection(state,role)), rows(piles.pile(raw,role));
        extend(board,rows);
    }
    Obj past = field(state,KEY(public_combat_history));
    if (truth(past)) {
        Ref build(ATTR(fast,past_rows)), rows(PyObject_CallOneArg(build,past));
        extend(board,rows);
    }
    Obj history = field(state,KEY(observed_history));
    if (truth(history)) {
        Ref memo(ATTR(fast,timeline)), build(ATTR(fast,history_row));
        Ref input(PyTuple_Pack(6,history,memo.x,encode.x,build.x,at(spec,4),at(spec,5)));
        Ref rows(timeline(nullptr,input));
        extend(board,rows);
    }
    Ref encoder(ATTR(fast,encode_actions)), view(Py_BuildValue("{s:O,s:O}","records",board.x,"refs",refs.x));
    Ref menu(PyObject_CallFunctionObjArgs(encoder.x,state,actions,view.x,nullptr));
    Ref cache(ATTR(fast,commands)), command(ATTR(fast,command));
    check(PyDict_Check(cache.x));
    if (PyDict_Size(cache)>=2048) PyDict_Clear(cache);
    Ref input(PyTuple_Pack(6,field(menu,KEY(records)),field(menu,KEY(refs)),board.x,encode.x,cache.x,command.x));
    Ref rows(commands(nullptr,input)), bindings(PySequence_Tuple(field(menu,KEY(bindings))));
    return PyTuple_Pack(4,board.x,at(rows,0),at(rows,1),bindings.x);
}
#undef KEY
} // namespace combat_board

Obj combat_project(Obj, Obj args) try {
    Obj fast, state, actions, source, spec;
    if (!PyArg_ParseTuple(args,"OO!OOO",&fast,&PyDict_Type,&state,&actions,&source,&spec)) return nullptr;
    return combat_board::run(fast,state,actions,source,spec);
} ENTRY_END
