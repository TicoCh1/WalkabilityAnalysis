#pragma once
// Canonical directed movement/entry cost and heap ordering shared by kernels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>
using U=uint32_t;
struct XY{double x,y;};
struct Arc{U u,v,p,forward;double move,delay;};
static_assert(sizeof(Arc)==32);
inline double entered_cost(const Arc& a){return a.move+a.delay;}
inline double interior_cost(const Arc& a,double fraction){return fraction*a.move;}
template<class T>void read(std::ifstream& f,T* p,size_t n){
 if(!f.read(reinterpret_cast<char*>(p),sizeof(T)*n))throw std::runtime_error("Truncated input");
}
struct MinTimeHeap{
 using Item=std::pair<double,U>;
 std::vector<Item> items;
 void clear(){items.clear();}
 bool empty()const{return items.empty();}
 void push(U node,double time){items.emplace_back(time,node);std::push_heap(items.begin(),items.end(),std::greater<Item>());}
 Item pop(){std::pop_heap(items.begin(),items.end(),std::greater<Item>());auto item=items.back();items.pop_back();return item;}
};
