// Private bounded specialization of schema15.calc_combat.coupled_search.
// No approximation: unrepresented effects, exceptional transitions or input
// representations discard the entire search and return to the Python oracle.
namespace exact_search {
using Obj = PyObject *;
using I = long long;
constexpr int foes = 5, moves = 10, choices = 50;
constexpr int objectives = 9;
constexpr I absent = -1000001;

void require(bool ok) {
    if (!ok) throw Unsupported{};
}
int count(Obj t, int limit) {
    require(PyTuple_CheckExact(t) && PyTuple_GET_SIZE(t) <= limit);
    return int(PyTuple_GET_SIZE(t));
}
void size(Obj t, int n) { require(count(t, n) == n); }
Obj at(Obj x, int j) { return PyTuple_GET_ITEM(x, j); }
I integer(Obj v, I low = 0, I high = 1000000) {
    require(PyLong_CheckExact(v));
    int overflow = 0;
    I n = PyLong_AsLongLongAndOverflow(v, &overflow);
    require(!overflow && n >= low && n <= high);
    return n;
}
I opt(Obj v) { return v == Py_None ? absent : integer(v); }
bool boolean(Obj x) {
    require(PyBool_Check(x));
    return x == Py_True;
}
bool text(Obj v, const char* s) {
    require(PyUnicode_CheckExact(v));
    return PyUnicode_CompareWithASCIIString(v, s) == 0;
}
struct Actor {
    I hp, block, maximum, hard, shell, shell_max, poison, accelerant, regen, doom, plating;
    I thorns, strangle, artifact, weak, vulnerable, strength, dex, frail, accuracy;
    bool orichalcum, revives, secondary, raw;
    bool operator==(const Actor &) const = default;
};
Actor body(Obj t) {
    size(t, 33);
    // Unsupported hook ordering and interception always use the full oracle.
    for (int j : {3, 4, 5, 11, 20}) require(integer(at(t, j)) == 0);
    size(at(t, 9), 0);
    require(at(t, 10) == Py_None && at(t, 12) == Py_None &&
            !boolean(at(t, 29)) && !boolean(at(t, 30)));
    auto x = [&](int j) { return integer(at(t, j)); };
    return {x(0), x(1), x(2), opt(at(t, 6)), opt(at(t, 7)), opt(at(t, 8)),
            x(13), integer(at(t, 14), 0, 40), x(15), x(16), x(17), x(19), x(21),
            x(22), x(23), x(24), integer(at(t, 25), -1000000), integer(at(t, 26), -1000000),
            x(27), x(28), boolean(at(t, 18)), boolean(at(t, 31)), boolean(at(t, 32)), false};
}
struct Hit { I amount, base; bool raw; };
using Stream = std::vector<Hit>;
struct Target {
    int index;
    I amount, strength, weak, vigor, vulnerable;
    bool nib;
};
struct Play {
    int id, group, n, hits, repeats;
    I cost, block, energy, next, draw, discard, block_basis;
    bool base, preview, basis, shiv, attack, strip, remove, damage;
    Target targets[foes];
    int effects;
    std::pair<int, I> changes[4];
};
Play play(Obj t, int n, int id, int group) {
    size(t, 30);
    Play a{};
    a.id = id;
    a.group = group;
    a.cost = integer(at(t, 0));
    a.attack = integer(at(t, 1), 0, 2) == 1;
    a.block = integer(at(t, 2));
    a.n = count(at(t, 3), n);
    a.damage = count(at(t, 4), n) != 0;
    a.hits = int(integer(at(t, 5), 0, 32));
    a.repeats = int(integer(at(t, 6), 1, 8));
    a.energy = integer(at(t, 7));
    a.next = integer(at(t, 8));
    // Stars, waivers, Burst, X-cost, heals, extra cards, HP costs, changing
    // dexterity and thorns have additional state in the original transition.
    for (int j : {9, 11, 15, 16, 19, 24, 25}) require(integer(at(t, j)) == 0);
    size(at(t, 10), 3);
    for (int j=0; j<3; ++j) require(integer(at(at(t, 10), j)) == 0);
    require(text(at(t, 13), "") && !boolean(at(t, 28)));
    integer(at(t, 14));
    a.draw = integer(at(t, 17));
    a.discard = integer(at(t, 18));
    a.remove = boolean(at(t, 20));
    a.strip = boolean(at(t, 21));
    a.base = boolean(at(t, 22));
    a.block_basis = at(t, 23) == Py_None ? absent : integer(at(t, 23), -1000000);
    a.preview = boolean(at(t, 26));
    a.basis = count(at(t, 27), n) != 0;
    a.shiv = text(at(t, 29), "CARD.SHIV");
    if (a.damage) size(at(t, 4), a.n);
    if (a.basis) size(at(t, 27), a.n);
    unsigned used = 0;
    for (int j=0; j<a.n; ++j) {
        auto &target = a.targets[j];
        target.index = int(integer(at(at(t, 3), j), 0, n-1));
        require(!(used & (1u << target.index)));
        used |= 1u << target.index;
        if (a.damage) target.amount = integer(at(at(t, 4), j));
        if (a.basis) {
            Obj v = at(at(t, 27), j);
            size(v, 5);
            target.strength = integer(at(v, 0), -1000000);
            target.weak = integer(at(v, 1));
            target.vigor = integer(at(v, 2));
            target.nib = boolean(at(v, 3));
            target.vulnerable = integer(at(v, 4));
        }
    }
    a.effects = count(at(t, 12), 4);
    for (int i=0; i<a.effects; ++i) {
        Obj effect = at(at(t, 12), i);
        size(effect, 2);
        Obj key = at(effect, 0);
        int k = text(key, "weak") ? 1 : text(key, "poison") ? 2 :
                text(key, "vulnerable") ? 3 : text(key, "strangle") ? 4 : 0;
        require(k != 0);
        a.changes[i] = {k, integer(at(effect, 1))};
    }
    return a;
}
struct State {
    Actor player;
    std::array<Actor, foes> enemy;
    I energy, next, vigor, nib, nunchaku, plays, hand;
    I blocked, dealt;
    unsigned used;
    bool operator==(const State &) const = default;
};
struct Node {
    State state;
    std::array<int, moves> path;
    int depth;
};
I modified(I base, const Actor &p, const Actor &e, I vigor=0, bool nib=false) {
    return std::max<I>(0, base + p.strength + vigor) * (p.weak ? 75 : 100) *
           (e.vulnerable ? 150 : 100) * (nib ? 2 : 1) / 10000;
}
I damage(Actor &a, I amount, bool bypass=false) {
    I absorbed = bypass ? 0 : std::min(amount, a.block);
    a.block -= absorbed;
    I loss = amount - absorbed;
    if (a.hard != absent) loss = std::min(loss, a.hard);
    if (a.shell != absent) loss = std::min(loss, a.shell);
    loss = std::min(loss, a.hp);
    if (loss && loss == a.hp && a.revives) throw Unsupported{};
    a.hp -= loss;
    if (a.shell != absent) a.shell -= loss;
    return amount - absorbed;
}
void poison(Actor &a, I accelerant) {
    I ticks = std::min(a.poison, 1 + accelerant);
    while (ticks-- > 0 && a.hp) {
        damage(a, a.poison, true);
        --a.poison;
    }
}
void finish(Actor &a) {
    if (a.regen) {
        require(a.maximum > 0);
        a.hp = std::min(a.maximum, a.hp+a.regen);
        --a.regen;
    }
    if (a.doom >= a.hp && a.hp) {
        require(!a.revives);
        a.hp = 0;
    }
    a.block += a.plating + 6*int(a.orichalcum && !a.block);
}
struct World {
    int n = 0, cards = 0, variants = 0;
    I initial_hp = 0, initial_hits = 0;
    Stream hits[foes];
    std::array<int, moves> classes{};
    std::array<Play, choices> options{};
    std::vector<std::pair<I,bool>> ticks;
    int alive(const State &s) const {
        int count = 0;
        for (int j=0; j<n; ++j) count += (s.enemy[j].hp > 0);
        return count;
    }
    void cascade(State &s, int i) const {
        const auto &e = s.enemy[i];
        if (e.hp || e.secondary) return;
        for (int j=0; j<n; ++j)
            if (s.enemy[j].hp && !s.enemy[j].secondary) return;
        for (int j=0; j<n; ++j) {
            require(!s.enemy[j].hp || !s.enemy[j].revives);
            s.enemy[j].hp = 0;
        }
    }
    void end(State &s, I &landed, I &unblocked) const {
        Actor &p = s.player;
        if (!p.hp || !alive(s)) return;
        I doom = p.doom;
        p.doom = 0;
        finish(p);
        for (auto [amount,bypass] : ticks) {
            if (!p.hp) break;
            damage(p, amount == -1 ? s.hand : amount, bypass);
        }
        if (doom >= p.hp && p.hp) {
            require(!p.revives);
            p.hp = 0;
        }
        if (!p.hp) return;
        for (int i=0; i<n; ++i) {
            auto &e = s.enemy[i];
            if (!e.hp) continue;
            e.block = 0;
            e.shell = e.shell_max;
            poison(e, p.accelerant);
            cascade(s, i);
        }
        for (int i=0; i<n; ++i) {
            auto &e = s.enemy[i];
            if (!e.hp) continue;
            for (const Hit &h : hits[i]) {
                if (!p.hp || !e.hp) break;
                I value = h.amount;
                if (h.raw) value = modified(value, e, p);
                else if (e.raw) {
                    require(h.base != absent);
                    value = modified(h.base, e, p);
                }
                if (p.thorns) damage(e, p.thorns);
                unblocked += damage(p, value);
                ++landed;
            }
            cascade(s, i);
        }
        if (!p.hp || !alive(s)) return;
        I accelerant = 0;
        for (int i=0; i<n; ++i) {
            auto &e = s.enemy[i];
            if (!e.hp) continue;
            finish(e);
            cascade(s, i);
            if (e.hp) accelerant += e.accelerant;
        }
        if (alive(s)) {
            p.shell = p.shell_max;
            poison(p, accelerant);
        }
    }
    bool advance(State &s, const Play &a, int &flags) const {
        if (s.energy < a.cost || s.plays == 0) return false;
        Actor &p = s.player;
        bool legal = a.n == 0;
        for (int j=0; j<a.n; ++j) legal |= s.enemy[a.targets[j].index].hp > 0;
        if (!legal) return false;
        s.energy -= a.cost;
        for (int rep=0; rep<a.repeats && p.hp && alive(s); ++rep) {
            require(a.n != 1 || s.enemy[a.targets[0].index].hp);
            require(a.block_basis == absent || p.dex == a.block_basis);
            I block = a.base ? std::max<I>(0, a.block + p.dex)*(p.frail ? 3 : 4)/4 : a.block;
            p.block += block;
            s.blocked += block;
            s.energy += a.energy;
            s.next += a.next;
            if (s.plays != absent && s.plays > 0) --s.plays;
            I strangles[foes];
            for (int i=0; i<n; ++i) strangles[i] = s.enemy[i].strangle;
            for (int j=0; j<a.n; ++j) {
                Actor &e = s.enemy[a.targets[j].index];
                if (!e.hp) continue;
                if (a.remove) e.block = 0;
                if (a.strip) e.artifact = 0;
            }
            for (int h=0; a.damage && h<a.hits && p.hp; ++h) {
                // All eligible targets finish this hit, even on retaliation.
                for (int j=0; j<a.n; ++j) {
                    const auto &t = a.targets[j];
                    Actor &e = s.enemy[t.index];
                    if (!e.hp) continue;
                    I amount = t.amount;
                    if (a.preview) {
                        require(!a.basis || (t.strength == p.strength && t.weak == p.weak &&
                                t.vigor == s.vigor && t.nib == (s.nib == 1) &&
                                t.vulnerable == e.vulnerable));
                    } else {
                        amount = modified(amount, p, e, s.vigor + (a.shiv ? p.accuracy : 0), s.nib == 1);
                    }
                    if (e.thorns) damage(p, e.thorns);
                    damage(e, amount);
                    s.dealt += amount;
                    cascade(s, t.index);
                }
            }
            for (int j=0; j<a.n; ++j) {
                int i = a.targets[j].index;
                Actor &e = s.enemy[i];
                for (int k=0; k<a.effects; ++k) {
                    auto [kind,value] = a.changes[k];
                    if (!value || !e.hp) continue;
                    if (e.artifact) { --e.artifact; continue; }
                    if (kind == 1) {
                        if (!e.weak) {
                            for (const auto &hit : hits[i]) {
                                if (hit.raw) continue;
                                require(hit.base != absent);
                                e.raw = true;
                            }
                        }
                        e.weak += value;
                    } else if (kind == 2) e.poison += value;
                    else if (kind == 3) e.vulnerable += value;
                    else e.strangle += value;
                }
            }
            for (int i=0; i<n; ++i) {
                Actor &e = s.enemy[i];
                if (!p.hp || !e.hp || !strangles[i]) continue;
                damage(e, strangles[i], true);
                cascade(s, i);
            }
            if (a.attack) {
                s.vigor = 0;
                if (s.nib != absent) s.nib = s.nib == 1 ? 10 : s.nib-1;
                if (s.nunchaku != absent) {
                    s.energy += (s.nunchaku == 1);
                    s.nunchaku = s.nunchaku == 1 ? 10 : s.nunchaku-1;
                }
            }
        }
        if (a.draw || a.discard) {
            flags |= a.draw ? 2 : 4;
            return false;
        }
        s.hand = std::max<I>(0, s.hand-1);
        s.used |= 1u << a.group;
        return true;
    }
};
struct Score {
    I value = -1;
    std::array<int,moves> path{};
    int depth = 0;
};
Obj run(World &w, const State &initial, int cap) {
    // De-duplicate at insertion. A FIFO queue preserves the reference's first
    // path to each state. Once the first excess state is seen, still execute
    // every remaining expansion in the first cap nodes for its reasons.
    std::vector<Node> queue;
    queue.reserve(cap);
    queue.push_back({initial,{},0});
    // At most ten physical cards. Used-card masks partition candidates but
    // never prove equality. Keep the FIFO in insertion order. Links use
    // one-based indices so zero remains the end marker at cap 256.
    std::array<uint16_t, 1 << moves> heads{};
    std::array<uint16_t, 256> links;
    heads[0] = 1;
    links[0] = 0;
    Score result[objectives];
    int flags = 0;
    for (size_t cursor=0; cursor<queue.size(); ++cursor) {
        const Node &node = queue[cursor];
        const State &s = node.state;
        State ended = s;
        I hits = 0, unblocked = 0;
        w.end(ended, hits, unblocked);
        bool survived = ended.player.hp > 0, killed = !w.alive(ended);
        bool full = survived && !unblocked && hits == w.initial_hits;
        I values[objectives] = {s.blocked, s.dealt, w.n-w.alive(s), w.initial_hp-ended.player.hp,
                                full, killed, survived, killed && survived, full && killed};
        for (int i=0; i<objectives; ++i) {
            Score &r = result[i];
            if (cursor && !(i==3 ? values[i]<r.value : values[i]>r.value)) continue;
            r = {values[i], node.path, node.depth};
        }
        if (!s.player.hp || !w.alive(s)) continue;
        for (int i=0; i<w.variants; ++i) {
            const auto &a = w.options[i];
            if (s.used & (1u << a.group)) continue;
            if (a.group && w.classes[a.group] == w.classes[a.group-1] &&
                    !(s.used & (1u << (a.group-1)))) continue;
            State next = s;
            if (!w.advance(next, a, flags) || (flags & 1)) continue;
            auto &head = heads[next.used];
            uint16_t link = head;
            while (link && !(queue[link-1].state == next)) link = links[link-1];
            if (link) continue;
            if (int(queue.size()) == cap) { flags |= 1; continue; }
            require(node.depth < moves);
            Node child{next,node.path,node.depth+1};
            child.path[node.depth] = a.id;
            links[queue.size()] = head;
            queue.push_back(child);
            head = uint16_t(queue.size());
        }
    }
    Ref values(PyTuple_New(objectives));
    for (int i=0; i<objectives; ++i) {
        const auto &r = result[i];
        Ref path(PyTuple_New(r.depth));
        for (int j=0; j<r.depth; ++j) {
            Ref index(PyLong_FromLong(r.path[j]));
            PyTuple_SET_ITEM(path.p, j, Py_NewRef(index.p));
        }
        Ref pair(Py_BuildValue("(LO)", r.value, path.p));
        PyTuple_SET_ITEM(values.p, i, Py_NewRef(pair.p));
    }
    return Py_BuildValue("(iiO)", int(queue.size()), flags, values.p);
}
Obj expand(Obj, Obj args) {
    Obj budget, fight, classes, rows;
    if (!PyArg_ParseTuple(args, "OOOO", &budget, &fight, &classes, &rows)) return nullptr;
    return checked([&]() -> Obj {
        int cap = int(integer(budget,1,256));
        size(fight,17);
        World w{};
        State start{};
        w.n = count(at(fight,1),foes);
        require(w.n > 0);
        size(at(fight,2),w.n);
        start.player = body(at(fight,0));
        w.initial_hp = start.player.hp;
        require(w.initial_hp > 0);
        for (int i=0; i<w.n; ++i) {
            start.enemy[i] = body(at(at(fight,1),i));
            require(start.enemy[i].hp > 0);
            Obj stream = at(at(fight,2),i);
            int nhits = count(stream,64);
            for (int j=0; j<nhits; ++j) {
                Obj hit = at(stream,j);
                size(hit,3);
                bool raw = text(at(hit,1), "raw");
                require(raw || text(at(hit,1), "capped"));
                w.hits[i].push_back({integer(at(hit,0)),opt(at(hit,2)),raw});
            }
            w.initial_hits += nhits;
        }
        start.energy = integer(at(fight,3));
        size(at(fight,4),3);
        for (int i=0; i<3; ++i) require(integer(at(at(fight,4),i)) == 0);
        integer(at(fight,5));
        require(!integer(at(fight,6)));
        start.vigor = integer(at(fight,7));
        start.nib = opt(at(fight,8));
        start.nunchaku = opt(at(fight,9));
        opt(at(fight,10));
        start.plays = opt(at(fight,11));
        start.next = integer(at(fight,12));
        require(boolean(at(fight,13)));
        Obj ticks = at(fight,14);
        int nticks = count(ticks,20);
        for (int i=0; i<nticks; ++i) {
            Obj pair = at(ticks,i);
            size(pair,2);
            w.ticks.emplace_back(integer(at(pair,0),-1), boolean(at(pair,1)));
        }
        start.hand = integer(at(fight,15));
        boolean(at(fight,16));
        w.cards = count(rows,moves);
        size(classes,w.cards);
        for (int i=0; i<w.cards; ++i) {
            w.classes[i] = int(integer(at(classes,i),0,i));
            Obj variants = at(rows,i);
            int n = count(variants,foes);
            require(n > 0);
            for (int j=0; j<n; ++j) {
                w.options[w.variants] = play(at(variants,j), w.n, w.variants, i);
                ++w.variants;
            }
        }
        return run(w,start,cap);
    });
}
} // namespace exact_search
