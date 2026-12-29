#pragma once
#include "BackgroundQuality.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace mesh_io {

template<class View>
void checkBackground(View tree,const std::string& name) {
    mesh::BackgroundQuality q;
    try {q=mesh::checkBackground(tree);}
    catch (const std::invalid_argument& e) {throw std::invalid_argument(name+": "+e.what());}
    std::ostringstream line;
    line<<std::setprecision(17)<<"  background OK "<<name<<" leaves="<<q.leaves
        <<" levels="<<q.minLevel<<".."<<q.maxLevel<<" min_edge="<<q.minEdge<<" max_edge="<<q.maxEdge
        <<" max_aspect="<<q.maxAspect<<" worst_leaf="<<q.worstLeaf
        <<" hanging_subfaces="<<q.hangingSubfaces;
    std::cout<<line.str()<<'\n';
}
} // namespace mesh_io
