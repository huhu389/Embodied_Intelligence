// Draw the exact compound pieces used for contact in GearWorld.
export function equipmentMesh({T,box,cyl},g,o){
  const w=o.w/1000,z=o.h/2000;
  for(const [kind,a,b,h,x,y,level,color,angle] of o.solids){
    const pos=[color,x/1000,y/1000,level/1000-z];
    const mesh=kind==='cylinder'?cyl(g,a/2000,h/1000,...pos):box(g,a/1000,b/1000,h/1000,...pos);
    mesh.rotation.z=angle;
  }
  // Surface details over the faceted collision rings. The centre stays open.
  if(o.family==='A'){
    for(const side of [-1,1]){
      const rim=new T.Mesh(new T.RingGeometry(.01625,.0238,64),
        new T.MeshStandardMaterial({color:0xc8d4df,metalness:.38,roughness:.32}));
      rim.position.set(0,side*.025,.0121-z);g.add(rim);
      for(const sign of [-1,1]){
        box(g,.0017,.004,.00055,0x0e1923,sign*.019,side*.016,.01835-z);
        cyl(g,.0018,.0006,0x8596a5,sign*.019,side*.007,.01835-z);
      }
    }
  }else if(o.family==='B'){
    box(g,.012,.007,.0005,0xb22d1e,0,.013,z+.0002);
    box(g,.008,.002,.004,0x13232d,0,.020,z-.0035);
  }
  const canvas=document.createElement('canvas');
  canvas.width=405;canvas.height=125;
  const ctx=canvas.getContext('2d');
  ctx.fillStyle='white';ctx.fillRect(0,0,405,125);ctx.fillStyle='#0b1015';
  [...o.bars].forEach((v,k)=>{if(v==='1')ctx.fillRect(35+5*k,5,5,78)});
  ctx.font='bold 37px monospace';ctx.textAlign='center';ctx.fillText(o.name,202,118);
  const map=new T.CanvasTexture(canvas);
  const width=o.family==='A'?.024:Math.min(w*.76,.037);
  const label=new T.Mesh(new T.PlaneGeometry(width,width*.31),new T.MeshBasicMaterial({map}));
  label.position.set(0,o.label_y,z+(o.family==='D'?-.005:.0004));
  g.add(label);
  const beam=box(g,width,.0015,.001,0xff391c,0,label.position.y,label.position.z+.001);
  beam.material.emissive.setHex(0xff3017);
  beam.visible=false;beam.name='beam';
}
