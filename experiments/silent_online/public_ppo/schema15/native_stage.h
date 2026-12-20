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

    void emit(Obj tags, Obj frozen, int target, int end, int kind, float weight) {
        for (int j=0;j<size(tags);++j) ids.push_back(integer(at(tags,j)));
        int slot=-1;
        if (frozen!=Py_None) {
            auto [it, fresh]=intern.try_emplace(frozen,int(intern.size()));
            slot=it->second;
            if (fresh) {
                Ref values(ATTR(frozen,row));
                const auto& data = cache->frozen(values);
                prior.insert(prior.end(), data.begin(), data.end());
            }
        }
        nodes.push_back({end,int(ids.size()),slot,target,kind,weight});
    }

    void visit(Obj row, int kind, float weight, std::vector<Entry::Part>* parts=nullptr) {
        Ref tags(ATTR(row,tags)), children(ATTR(row,children)), frozen(ATTR(row,prior)), target(ATTR(row,target));
        auto index=nodes.size();
        int dest=target==Py_None?-1:int(integer(target));
        emit(tags,frozen,dest,0,kind,weight);
        auto offset=parts ? parts->size() : 0;
        if (parts) parts->emplace_back(tags.x,frozen.x,dest,weight);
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
            visit(child,0,float(1/std::sqrt(double(count))),parts);
        }
        nodes[index].end=int(nodes.size());
        if (parts) (*parts)[offset].end=int(parts->size());
    }

    void root(Obj row, int kind, float weight) {
        auto& parts=cache->get(row).parts;
        if (parts.empty()) {
            std::vector<Entry::Part> plan;
            visit(row,kind,weight,&plan);
            if (plan.size()<=64) parts.swap(plan);
            return;
        }
        int start=int(nodes.size());
        for (const auto& part:parts) {
            bool root=&part==parts.data();
            emit(part.tags,part.prior,part.target,start+part.end,
                 root?kind:0,root?weight:part.weight);
        }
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
            Ref live_row(ATTR(row,live)), pairs(ATTR(live_row,pairs));
            Obj first=at(pairs,0);
            check(integer(at(first,0))==0,"Missing history age");
            double t=std::abs(PyFloat_AsDouble(at(first,1)));
            check(t>0 && !PyErr_Occurred());
            w=float(1/std::sqrt(t*counts[kind]));
        }
        s.roots.push_back(int(s.nodes.size()));
        s.positions.push_back(kind>=3?0:++live);
        s.root(row,kind,w);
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
    // The returned byte buffers are owned by the NumPy views in Staged.
    // Supply their addresses together, avoiding nine temporary ctypes wrappers.
    Ref addresses(PyTuple_New(9));
    Obj buffers[]={nodes.x,at(csr,0),at(csr,1),at(csr,2),at(csr,3),at(csr,4),ids.x,prior.x,links.x};
    for (int i=0;i<9;++i) {
        Obj address=PyLong_FromVoidPtr(PyBytes_AS_STRING(buffers[i]));
        check(address);
        PyTuple_SET_ITEM(addresses.x,i,address);
    }
    return Py_BuildValue("(OOOOOiO)",nodes.x,csr.x,ids.x,prior.x,links.x,
                         1+live+(counts[3]>0)+(counts[4]>0),addresses.x);
} ENTRY_END
