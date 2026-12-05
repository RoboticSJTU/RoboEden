#include <coal/BVH/BVH_model.h>
#include <coal/collision.h>
#include <Eigen/Core>
#include <fstream>
#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>
using namespace coal;
template<class T> T read(std::ifstream& f){T x;f.read(reinterpret_cast<char*>(&x),sizeof(x));if(!f)throw std::runtime_error("truncated input");return x;}
int main(int argc,char**argv){
 if(argc!=3)return 2;
 std::ifstream in(argv[1],std::ios::binary);auto n=read<uint32_t>(in),l=read<uint32_t>(in),p=read<uint32_t>(in);
 std::vector<std::pair<uint32_t,uint32_t>> pairs;
 for(unsigned i=0;i<p;++i){auto a=read<uint32_t>(in),b=read<uint32_t>(in);pairs.emplace_back(a,b);}
 std::vector<std::shared_ptr<BVHModel<OBBRSS>>> models;
 for(unsigned i=0;i<l;++i){
  auto nv=read<uint32_t>(in),nt=read<uint32_t>(in);std::vector<Vec3s> vs(nv);std::vector<Triangle> ts(nt);
  for(auto&v:vs)for(int k=0;k<3;++k)v[k]=read<double>(in);
  for(auto&t:ts)for(int k=0;k<3;++k)t[k]=read<uint32_t>(in);
  auto m=std::make_shared<BVHModel<OBBRSS>>();m->beginModel(nt,nv);m->addSubModel(vs,ts);m->endModel();models.push_back(m);
 }
 std::ofstream out(argv[2],std::ios::binary);CollisionRequest request;request.num_max_contacts=1;request.enable_contact=false;
 unsigned count=0;
 for(unsigned i=0;i<n;++i){
  std::vector<Transform3s> poses(l);
  for(unsigned j=0;j<l;++j){Matrix3s r;Vec3s t;for(int a=0;a<3;++a){for(int b=0;b<3;++b)r(a,b)=read<double>(in);t[a]=read<double>(in);}poses[j]=Transform3s(r,t);}
  uint8_t valid=1;
  for(auto pair:pairs){CollisionResult result;collide(models[pair.first].get(),poses[pair.first],models[pair.second].get(),poses[pair.second],request,result);if(result.isCollision()){valid=0;break;}}
  out.write(reinterpret_cast<char*>(&valid),1);count+=valid;
 }
 std::cout<<"mesh self-free "<<count<<" / "<<n<<"\n";
}
