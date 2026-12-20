// ABI 1 staging for already projected decisions. Use the same validation and
// CSR packer as accelerated.py and preserve every occurrence in preorder.
struct Stage {
    Cache* cache;
    struct Node { int32_t end, tag_end, prior, target, kind; float weight; };
    static_assert(sizeof(Node) == 24);
    std::vector<Node> nodes;
    std::vector<int32_t> ids, roots, positions, refs;
    std::vector<float> prior;
    std::unordered_map<Obj,int> intern;

    void visit(Obj row, int kind, float weight) {
        Ref tags(ATTR(row,tags)), children(ATTR(row,children)), frozen(ATTR(row,prior)), target(ATTR(row,target));
        for (int j=0;j<size(tags);++j) ids.push_back(integer(at(tags,j)));
        int slot=-1;
        if (frozen!=Py_None) {
            auto [it, fresh]=intern.emplace(frozen.x,int(intern.size()));
            slot=it->second;
            if (fresh) {
                Ref values(ATTR(frozen,row));
                const auto& data = cache->frozen(values);
                prior.insert(prior.end(), data.begin(), data.end());
            }
        }
        auto index=nodes.size();
        nodes.push_back({0,int(ids.size()),slot,target==Py_None?-1:int(integer(target)),kind,weight});
        for(int i=0;i<size(children);++i) {
            Obj child=at(children,i);
            Ref role(ATTR(child,role)), rel(ATTR(child,relation));
            int count=1;
            if (!is(role,"overflow") && !is(role,"prior")) {
                for(int j=0;j<size(children);++j) if(i!=j) {
                    Ref other(ATTR(at(children,j),role));
                    if(equal(role,other)) {
                        Ref relation(ATTR(at(children,j),relation));
                        count+=equal(rel,relation);
                    }
                }
            }
            visit(child,0,float(1/std::sqrt(double(count))));
        }
        nodes[index].end=int(nodes.size());
    }
};

Obj prepare_actor(Obj, Obj args) try {
    Obj decision, references, specs, capsule;
    long vocab;
    if(!PyArg_ParseTuple(args,"OOlOO",&decision,&references,&vocab,&specs,&capsule)) return nullptr;
    Ref params(Py_BuildValue("(OOlO)",decision,references,vocab,capsule));
    Ref checked(validate(nullptr,params));
    Ref board(ATTR(decision,board)),menu(ATTR(decision,menu)),refs(ATTR(decision,refs));
    Ref pack_args(PyTuple_Pack(4,board.x,menu.x,specs,capsule));
    Ref csr(pack(nullptr,pack_args));
    Stage s{cache_ptr(capsule)};
    s.nodes.reserve(128);
    s.ids.reserve(512);
    s.prior.reserve(128*32);
    s.positions.reserve(size(board));
    s.roots.reserve(size(board));
    s.refs.reserve(2*size(menu));
    std::vector<int> kinds;
    int counts[5]={}, live=0;
    for(int i=0;i<size(board);++i) {
        Ref role(ATTR(at(board,i),role));
        int kind=is(role,"enemy")?2:is(role,"history")?3:is(role,"past_enemy")?4:1;
        kinds.push_back(kind);
        ++counts[kind];
    }
    for(int i=0;i<size(board);++i) {
        Obj row=at(board,i);
        int kind=kinds[i];
        float w=1;
        if(kind>=3) {
            Ref fields(ATTR(row,fields)),age(PyMapping_GetItemString(fields,"age"));
            double t=std::abs(PyFloat_AsDouble(age));
            check(t>0 && !PyErr_Occurred());
            w=float(1/std::sqrt(t*counts[kind]));
        }
        s.roots.push_back(int(s.nodes.size()));
        s.positions.push_back(kind>=3?0:++live);
        s.visit(row,kind,w);
    }
    for(int i=0;i<size(menu);++i) {
        s.visit(at(menu,i),5,1);
        for(int j=0;j<2;++j) {
            long x=integer(at(at(refs,i),j));
            check(x<0 || (x<size(board) && s.positions[x]));
            s.refs.push_back(x<0?0:s.positions[x]);
        }
    }
    for(auto& node:s.nodes) if(node.target>=0) {
        check(node.target<size(board));
        node.target=s.roots[node.target];
    }
    Ref nodes(bytes(s.nodes)),ids(bytes(s.ids)),prior(bytes(s.prior)),links(bytes(s.refs));
    return Py_BuildValue("(OOOOOi)",nodes.x,csr.x,ids.x,prior.x,links.x,1+live+(counts[3]>0)+(counts[4]>0));
} ENTRY_END
