// The Python manifest supplies scalar addresses. Sort only present entries,
// then construct sparse pages in layout order without per-page dictionaries.
Obj fields(Obj, Obj args) try {
    Obj names, pairs;
    if (!PyArg_ParseTuple(args, "OO", &names, &pairs)) return nullptr;
    Ref result(PyDict_New());
    for (Py_ssize_t i=0; i<size(pairs); ++i) {
        Obj pair=at(pairs,i);
        check(PyDict_SetItem(result, at(names,integer(at(pair,0))), at(pair,1)) == 0);
    }
    return Py_NewRef(result.x);
} ENTRY_END

// For the closed set of frozen dataclasses in FastRows, call the original
// constructor in declaration order. Unknown overrides must never be dropped.
Obj updated(Obj, Obj args) try {
    Obj row, names, changes;
    if (!PyArg_ParseTuple(args, "OOO!", &row, &names, &PyDict_Type, &changes)) return nullptr;
    auto n=size(names);
    struct Args {
        Obj items[64]{};
        ~Args() { for (auto v:items) Py_XDECREF(v); }
    } argv;
    check(n<=64);
    Py_ssize_t remaining=PyDict_Size(changes);
    for (Py_ssize_t i=0; i<n; ++i) {
        Obj name=at(names,i);
        Obj value=PyDict_GetItemWithError(changes,name);
        if (value) {
            argv.items[i]=Py_NewRef(value);
            --remaining;
        } else {
            check(!PyErr_Occurred());
            check((argv.items[i]=PyObject_GetAttr(row,name)));
        }
    }
    check(!remaining,"Unexpected dataclass field");
    return PyObject_Vectorcall(reinterpret_cast<Obj>(Py_TYPE(row)),argv.items,n,nullptr);
} ENTRY_END

Obj numeric(Obj, Obj args) try {
    Obj values, index, designated, tags, record, sparse;
    long main;
    if (!PyArg_ParseTuple(args, "O!O!lOOOO", &PyDict_Type, &values, &PyDict_Type, &index,
                          &main, &designated, &tags, &record, &sparse)) return nullptr;
    struct Scalar { long addr; Obj value; };
    Scalar small[48];
    std::vector<Scalar> large;
    auto capacity=PyDict_Size(values);
    if (capacity>48) large.resize(capacity);
    Scalar* data=large.empty()?small:large.data();
    Py_ssize_t pos=0, n=0;
    Obj key, value;
    int mask=designated==Py_None ? 0 : 16;
    while (PyDict_Next(values,&pos,&key,&value)) {
        Obj addr=PyDict_GetItemWithError(index,key);
        check(addr,"Unknown scalar");
        if (value==Py_None) continue;
        check((PyLong_CheckExact(value) || PyBool_Check(value) || PyFloat_CheckExact(value)) &&
              std::isfinite(PyFloat_AsDouble(value)) && !PyErr_Occurred(),"Invalid scalar");
        long j=integer(addr);
        check(j>=0 && j/40<size(tags));
        data[n++]={j,value};
        if (designated!=Py_None && equal(key,designated)) mask=PyFloat_AsDouble(value)==0;
    }
    if (mask!=16 && is(designated,"payable_cost")) {
        auto flag=[&](const char* name) {
            Obj v=PyDict_GetItemString(values,name);
            return v && PyObject_IsTrue(v)==1;
        };
        mask|=2*flag("free_by_waiver") | 4*flag("costs_x") | 8*flag("is_unplayable");
    }
    std::sort(data,data+n,[](auto a,auto b){return a.addr<b.addr;});
    Ref extras(PyList_New(0)), result(PyTuple_New(2));
    PyTuple_SET_ITEM(result.x,1,Py_NewRef(extras.x));
    for (Py_ssize_t i=0; i<n;) {
        long page=data[i].addr/40;
        auto start=i;
        while (i<n && data[i].addr/40==page) ++i;
        Ref pairs(PyTuple_New(i-start)), lid(PyLong_FromLong(page));
        for (auto j=start; j<i; ++j) {
            Obj x=data[j].value;
            Ref v(PyBool_Check(x) ? PyLong_FromLong(x==Py_True) : Py_NewRef(x));
            Ref ordinal(PyLong_FromLong(data[j].addr%40));
            Obj pair=PyTuple_Pack(2,ordinal.x,v.x);
            check(pair);
            PyTuple_SET_ITEM(pairs.x,j-start,pair);
        }
        if (page==main) {
            Ref flags(PyLong_FromLong(mask));
            Obj live=PyObject_CallFunctionObjArgs(sparse,lid.x,pairs.x,flags.x,nullptr);
            check(live);
            PyTuple_SET_ITEM(result.x,0,live);
        } else {
            Ref live(PyObject_CallFunctionObjArgs(sparse,lid.x,pairs.x,nullptr));
            static Obj overflow=PyUnicode_InternFromString("overflow");
            Ref child(PyObject_CallFunctionObjArgs(record,overflow,at(tags,page),live.x,nullptr));
            check(PyList_Append(extras,child)==0);
        }
    }
    if (!PyTuple_GET_ITEM(result.x,0)) {
        Ref lid(PyLong_FromLong(main)), empty(PyTuple_New(0)), flags(PyLong_FromLong(mask));
        Obj live=PyObject_CallFunctionObjArgs(sparse,lid.x,empty.x,flags.x,nullptr);
        check(live);
        PyTuple_SET_ITEM(result.x,0,live);
    }
    return Py_NewRef(result.x);
} ENTRY_END

// An encoded card (including any raw index) only locates a cached projection.
// Group by structural equality of the projected records, never by encoding.
// The cache is episode-local and partitioned by role and enemy address map.
Obj cards(Obj, Obj args) try {
    Obj raw, role, refs, encode, build, memo, labels, counted, add_count, board;
    if (!PyArg_ParseTuple(args,"OOO!OOO!O!O!OO",&raw,&role,&PyDict_Type,&refs,&encode,
                          &build,&PyDict_Type,&memo,&PyDict_Type,&labels,&PyDict_Type,&counted,
                          &add_count,&board)) return nullptr;
    bool hand=board!=Py_None;
    check(!hand || PyList_Check(board));
    Ref seq(PySequence_Fast(raw,"Expected public cards"));
    auto n=PySequence_Fast_GET_SIZE(seq.x);
    struct Group { Obj entry; Py_ssize_t count; };
    std::vector<Group> groups;
    for (Py_ssize_t i=0; i<n; ++i) {
        Obj card=PySequence_Fast_GET_ITEM(seq.x,i);
        check(PyDict_Check(card));
        Ref key(PyObject_CallOneArg(encode,card));
        Obj item=PyDict_GetItemWithError(memo,key);
        if (!item) {
            check(!PyErr_Occurred());
            Ref row(PyObject_CallFunctionObjArgs(build,card,role,refs,nullptr));
            Ref next(PyLong_FromSsize_t(PyDict_Size(labels)));
            Obj label=hand ? Py_None : PyDict_SetDefault(labels,row,next);
            check(label);
            Ref pair(PyTuple_Pack(2,row.x,label));
            check(PyDict_SetItem(memo,key,pair)==0);
            item=pair;
        }
        if (hand) {
            Obj idx=PyDict_GetItemString(card,"index");
            Ref index(idx?Py_NewRef(idx):PyLong_FromSsize_t(i));
            int overflow=0;
            check(PyLong_CheckExact(index.x) &&
                  (PyLong_AsLongAndOverflow(index,&overflow)>=0 || overflow>0),"Invalid public address");
            Ref address(PyTuple_Pack(2,role,index.x)), pos(PyLong_FromSsize_t(PyList_GET_SIZE(board)));
            check(PyDict_Contains(refs,address)==0,"Duplicate local address");
            check(PyDict_SetItem(refs,address,pos)==0 && PyList_Append(board,at(item,0))==0);
        } else {
            auto found=std::find_if(groups.begin(),groups.end(),[&](const Group& g){
                return at(g.entry,1)==at(item,1);
            });
            if (found==groups.end()) groups.push_back({item,1});
            else ++found->count;
        }
    }
    if (hand) Py_RETURN_NONE;
    Ref result(PyTuple_New(groups.size()));
    for (size_t j=0; j<groups.size(); ++j) {
        auto [entry,count]=groups[j];
        Ref amount(PyLong_FromSsize_t(count)), key(PyTuple_Pack(2,at(entry,1),amount.x));
        Obj row=PyDict_GetItemWithError(counted,key);
        if (!row) {
            check(!PyErr_Occurred());
            Ref data(Py_BuildValue("{s:O}","count",amount.x));
            Ref updated(PyObject_CallFunctionObjArgs(add_count,at(entry,0),data.x,nullptr));
            check(PyDict_SetItem(counted,key,updated)==0);
            row=updated;
        }
        PyTuple_SET_ITEM(result.x,j,Py_NewRef(row));
    }
    return Py_NewRef(result.x);
} ENTRY_END

// Consume the existing checked host encoder's order. Bind each action to
// this board before consulting the per-episode immutable command cache.
Obj commands(Obj, Obj args) try {
    Obj raw, refs, board, encode, cache, build;
    if (!PyArg_ParseTuple(args,"OOO!OO!O",&raw,&refs,&PyList_Type,&board,
                          &encode,&PyDict_Type,&cache,&build)) return nullptr;
    Ref records(PySequence_Fast(raw,"Expected actions")), pairs(PySequence_Tuple(refs));
    check(size(pairs)==PySequence_Fast_GET_SIZE(records.x),"Invalid menu alignment");
    Ref result(PyTuple_New(size(pairs)));
    for (Py_ssize_t i=0; i<size(pairs); ++i) {
        Obj action=PySequence_Fast_GET_ITEM(records.x,i);
        check(PyDict_Check(action));
        Obj kind=PyDict_GetItemString(action,"kind"), pair=at(pairs,i);
        check(kind && size(pair)==2);
        long a=integer(at(pair,0));
        Obj row=a<0 ? Py_None : PyList_GetItem(board,a);
        check(row);
        Ref address(PyLong_FromVoidPtr(row)), encoded(PyObject_CallOneArg(encode,action));
        Ref key(PyTuple_Pack(3,address.x,at(pair,1),encoded.x));
        Obj item=PyDict_GetItemWithError(cache,key);
        if (!item) {
            check(!PyErr_Occurred());
            Ref value(PyObject_CallFunctionObjArgs(build,kind,action,row,at(pair,1),nullptr));
            Ref pinned(PyTuple_Pack(2,row,value.x));
            check(PyDict_SetItem(cache,key,pinned)==0);
            item=pinned;
        }
        PyTuple_SET_ITEM(result.x,i,Py_NewRef(at(item,1)));
    }
    return PyTuple_Pack(2,result.x,pairs.x);
} ENTRY_END

// Classify combat roots once. Only hand flags are read from sparse data,
// and the manifest supplies their ordinals.
Obj combat_rows(Obj, Obj args) try {
    Obj board, ticks;
    long playable, unplayable;
    if (!PyArg_ParseTuple(args,"O!Oll",&PyList_Type,&board,&ticks,&playable,&unplayable))
        return nullptr;
    Ref active(PyList_New(0)), blocked(PyList_New(0));
    int count=0, status=0;
    for (Py_ssize_t i=0; i<PyList_GET_SIZE(board); ++i) {
        Obj row=PyList_GET_ITEM(board,i);
        Ref role(ATTR(row,role));
        if (is(role,"hand")) {
            Ref prior(ATTR(row,prior)), live(ATTR(row,live)), pairs(ATTR(live,pairs));
            if (prior!=Py_None) {
                Ref identity(ATTR(prior,identity));
                int tick=PySet_Contains(ticks,identity);
                check(tick>=0);
                status|=tick;
            }
            bool can=false, never=false;
            for (Py_ssize_t j=0; j<size(pairs); ++j) {
                Obj pair=at(pairs,j);
                long k=integer(at(pair,0));
                if (k==playable) can=PyObject_IsTrue(at(pair,1))==1;
                if (k==unplayable) never=PyObject_IsTrue(at(pair,1))==1;
            }
            if (can) ++count;
            else if (!never) check(PyList_Append(blocked,row)==0);
        } else if (is(role,"enemy") || is(role,"player") || is(role,"relic") || is(role,"osty")) {
            check(PyList_Append(active,row)==0);
        }
    }
    return Py_BuildValue("(Oi(iO))",active.x,status,count,blocked.x);
} ENTRY_END

// For fixed_play on a simple_fight, resolve a single public play and the
// surviving hit streams. Unsupported cases return None to combat.play.
Obj fixed_outcome(Obj, Obj args) try {
    Obj fight, play, payload, base;
    if (!PyArg_ParseTuple(args,"OOOO!",&fight,&play,&payload,&PyDict_Type,&base)) return nullptr;
    Ref player(ATTR(fight,player)), enemies(ATTR(fight,enemies)), streams(ATTR(fight,intents));
    Ref energy(ATTR(fight,energy)), hand(ATTR(fight,hand_size)), health(ATTR(player,hp));
    Ref block(ATTR(player,block)), draw(ATTR(play,draw)), discard(ATTR(play,discard));
    using I=long long;
    // The existing integer search contract bounds the ordinary fast case.
    // Large public integers and non-integral base previews use Python.
    struct Fallback {};
    auto number=[](Obj v)->I {
        if (!v || !PyLong_CheckExact(v)) throw Fallback{};
        int overflow=0;
        long n=PyLong_AsLongAndOverflow(v,&overflow);
        if (overflow || n < -1000000 || n > 1000000) throw Fallback{};
        return n;
    };
    try {
        I cost=number(at(payload,0)), gain=number(at(payload,1)), target=number(at(payload,2));
        I damage=number(at(payload,3)), weak=number(at(payload,4)), shivs=number(at(payload,6));
        I hp=number(health), life=hp, guard=number(block)+gain;
        I killed=-1, changed=-1;
        Ref fields(PyDict_New());
        auto put=[&](Obj k, I n) {
            Ref v(PyLong_FromLongLong(n));
            check(k && PyDict_SetItem(fields,k,v)==0);
        };
#define FIELD(name, value) do { static Obj key=PyUnicode_InternFromString(#name); put(key,value); } while (0)
        if (target>=0) {
            Obj e=at(enemies,target);
            Ref thorns(ATTR(e,thorns)), ehp(ATTR(e,hp)), shield(ATTR(e,block));
            guard-=number(thorns);
            life=std::max(0LL,life+std::min(0LL,guard));
            guard=std::max(0LL,guard);
            if (damage>=number(ehp)+number(shield)) {
                Ref revives(ATTR(e,revives));
                if (PyObject_IsTrue(revives)) Py_RETURN_NONE;
                killed=target;
            } else if (weak) {
                FIELD(weak,weak);
                Ref existing(ATTR(e,weak));
                if (!number(existing)) changed=target;
            }
        }
        I drawn=number(draw), discarded=number(discard);
        bool escape=false;
        if (drawn && !discarded) {
            Ref key(ATTR(play,key));
            escape=is(key,"CARD.ESCAPE_PLAN");
        }
        if (!escape) FIELD(block_gained,gain);
        FIELD(block_removed,0);
        FIELD(artifact_spent,0);
        FIELD(charges_consumed,0);
        FIELD(charges_granted,0);
        FIELD(play_count,1);
        FIELD(damage,damage);
        FIELD(draw,drawn);
        FIELD(discard,discarded);
        FIELD(shivs_created,std::min(std::clamp(11-number(hand),0LL,10LL),shivs));
        FIELD(replay_granted,0);
        FIELD(energy_next_turn,0);
        FIELD(energy_now,number(energy)-cost);
        FIELD(aoe_kills_count,killed>=0);
        if (drawn || discarded)
            return Py_BuildValue("(O(s))",fields.x,discarded?"discard_choice":"hidden_draw");
        I hits=0, incoming=0, unblocked=0;
        for (I i=0; i<size(streams) && life; ++i) {
            if (i==killed) continue;
            Obj stream=at(streams,i);
            if (size(stream)>1000000 || size(streams)>5) Py_RETURN_NONE;
            for (I j=0; j<size(stream) && life; ++j) {
                Obj hit=at(stream,j);
                I x;
                if (i==changed) {
                    Ref raw(ATTR(hit,base)), strength(ATTR(at(enemies,i),strength));
                    x=std::max(0LL,number(raw)+number(strength))*3/4;
                } else {
                    Ref amount(ATTR(hit,amount));
                    x=number(amount);
                }
                ++hits;
                incoming+=x;
                guard-=x;
                if (guard<0) {
                    unblocked-=guard;
                    life=std::max(0LL,life+guard);
                    guard=0;
                }
            }
        }
        FIELD(incoming_hits,hits);
        FIELD(incoming_damage,incoming);
        FIELD(unblocked_damage,unblocked);
        FIELD(hp_loss,hp-life);
        FIELD(hp_after,life);
        FIELD(lethal,!life);
        FIELD(action_saves_hp,number(PyDict_GetItemString(base,"hp_loss"))-(hp-life));
        FIELD(action_stops_damage,number(PyDict_GetItemString(base,"incoming_damage"))-incoming);
#undef FIELD
        return Py_BuildValue("(O())",fields.x);
    } catch (Fallback&) { Py_RETURN_NONE; }
} ENTRY_END
