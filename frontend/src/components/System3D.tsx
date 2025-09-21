import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Stars, Html, Line, Effects } from "@react-three/drei";
import { useMemo, useRef, useState } from "react";
import * as THREE from "three";

type Star = { name:string; radius_sun:number; teff_K:number; color_rgb:[number,number,number];
              hz?:{inner_au:number; outer_au:number} };
type Planet = { name:string; radius_re:number; a_au:number; e:number; i_deg:number; Omega_deg:number;
                omega_deg:number; M0_deg:number; axial_tilt_deg:number; color_rgb:[number,number,number] };
type SceneSpec = { star:Star; planets:Planet[] };

const AU = 149_597_870_700;  // m
const R_SUN = 695_700_000;   // m
const R_EARTH = 6_371_000;   // m

// adaptamos escalas separadas para tamaño y distancia, con toggles
function useScales(distMode:"real"|"log"|"fit", sizeMode:"real"|"magnify") {
  let distScale = 1, sizeScale = 1;
  if (distMode==="real") distScale = 1/ (1e10);         // compresión lineal
  if (distMode==="log")  distScale = 1/ (3e9);          // curva visualmente agradable
  if (distMode==="fit")  distScale = 1/ (5e9);
  if (sizeMode==="magnify") sizeScale = 80;             // hace visibles planetas pequeños
  return { distScale, sizeScale };
}

function OrbitEllipse({a_au, e, Omega, i, omega, color="#888"}) {
  // genera puntos de la elipse en el plano orbital y los rota
  const N=256;
  const pts = useMemo(()=>{
    const a = a_au; const b = a*Math.sqrt(1-e*e);
    const geom: THREE.Vector3[] = [];
    for (let k=0;k<N;k++){
      const th = 2*Math.PI*k/N;
      const x = a*Math.cos(th) - a*e;
      const y = b*Math.sin(th);
      geom.push(new THREE.Vector3(x, y, 0));
    }
    // rotaciones 3D: Ω (Z), i (X), ω (Z)
    const m = new THREE.Matrix4()
      .makeRotationZ(THREE.MathUtils.degToRad(Omega))
      .multiply(new THREE.Matrix4().makeRotationX(THREE.MathUtils.degToRad(i)))
      .multiply(new THREE.Matrix4().makeRotationZ(THREE.MathUtils.degToRad(omega)));
    return geom.map(v=>v.applyMatrix4(m));
  },[a_au,e,Omega,i,omega]);
  return <Line points={pts} color={color} linewidth={1} />;
}

function PlanetMesh({p, star, distScale, sizeScale, tDays, onClick}:{p:Planet; star:Star; distScale:number; sizeScale:number; tDays:number; onClick:()=>void}) {
  // propaga posición usando elementos orbitales keplerianos (aprox. elíptica)
  const mesh = useRef<THREE.Mesh>(null!);
  const a = p.a_au; const e = p.e; const i = p.i_deg; const Omega = p.Omega_deg; const omega = p.omega_deg;
  const n = 2*Math.PI / (p as any).period_days || 2*Math.PI/ (365); // si no hay P, usa 1y
  const M = THREE.MathUtils.degToRad(p.M0_deg) + n * tDays;
  // resuelve E por iteración (Kepler)
  function solveE(M:number,e:number){let E=M, d=1; for(let k=0;k<15 && Math.abs(d)>1e-6;k++){d=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E)); E-=d;} return E;}
  const E = solveE(M,e); const cosE=Math.cos(E), sinE=Math.sin(E);
  const x_orb = a*(cosE - e); const y_orb = a*Math.sqrt(1-e*e)*sinE;

  // rota a 3D
  const pos = new THREE.Vector3(x_orb, y_orb, 0);
  const Rz_Omega = new THREE.Matrix4().makeRotationZ(THREE.MathUtils.degToRad(Omega));
  const Rx_i     = new THREE.Matrix4().makeRotationX(THREE.MathUtils.degToRad(i));
  const Rz_omega = new THREE.Matrix4().makeRotationZ(THREE.MathUtils.degToRad(omega));
  pos.applyMatrix4(Rz_Omega).applyMatrix4(Rx_i).applyMatrix4(Rz_omega);

  const radius_m = p.radius_re*R_EARTH; const starR_m = star.radius_sun*R_SUN;
  const radius_scene = (radius_m / starR_m) * sizeScale;  // relativo a R*
  const pos_scene = pos.clone().multiplyScalar(distScale * AU); // AU -> escena

  useFrame(()=>{ if(mesh.current){ mesh.current.position.copy(pos_scene); mesh.current.rotation.y += 0.005; }});
  return (
    <mesh ref={mesh} onClick={onClick}>
      <sphereGeometry args={[radius_scene, 64, 64]} />
      <meshStandardMaterial color={new THREE.Color(...p.color_rgb)} metalness={0.1} roughness={0.9}/>
    </mesh>
  );
}

export function System3D({scene}:{scene:SceneSpec}) {
  const [distMode, setDistMode] = useState<"real"|"log"|"fit">("fit");
  const [sizeMode, setSizeMode] = useState<"real"|"magnify">("magnify");
  const [selected, setSelected] = useState<any>(null);
  const [tDays, setTDays] = useState(0);
  const { distScale, sizeScale } = useScales(distMode, sizeMode);
  const starColor = new THREE.Color(...scene.star.color_rgb);
  const starR_scene = scene.star.radius_sun * (R_SUN / R_SUN) * sizeScale; // estrella ~1*sizeScale

  useFrame(({clock})=> setTDays(clock.getElapsedTime()/4)); // “tiempo” para animar órbitas

  return (
    <>
      <Canvas camera={{position:[0, 8, 24], fov:45}}>
        <color attach="background" args={[0x000000]} />
        <ambientLight intensity={0.2}/>
        <pointLight color={starColor} intensity={8} distance={100} />
        {/* Estrella */}
        <mesh>
          <sphereGeometry args={[starR_scene, 64, 64]} />
          <meshBasicMaterial color={starColor} />
          <Html center style={{color:"white"}}>{scene.star.name}</Html>
        </mesh>
        {/* HZ (anillo) */}
        {scene.star.hz && (
          <>
            <mesh rotation={[-Math.PI/2,0,0]}>
              <ringGeometry args={[scene.star.hz.inner_au*distScale*AU, scene.star.hz.outer_au*distScale*AU, 128]} />
              <meshBasicMaterial color="#00ff88" transparent opacity={0.12} side={THREE.DoubleSide}/>
            </mesh>
          </>
        )}
        {/* Órbitas y planetas */}
        {scene.planets.map((p,i)=>(
          <group key={p.name}>
            <OrbitEllipse a_au={p.a_au} e={p.e||0} Omega={p.Omega_deg||0} i={p.i_deg||0} omega={p.omega_deg||0}/>
            <PlanetMesh p={p as any} star={scene.star as any} distScale={distScale} sizeScale={sizeScale} tDays={tDays}
              onClick={()=>setSelected(p)} />
          </group>
        ))}
        <Stars radius={100} depth={50} count={1000} factor={2} saturation={0}/>
        <OrbitControls enableDamping makeDefault />
      </Canvas>

      {/* Controles UI */}
      <div style={{position:"fixed", top:12, left:12, background:"#111c", color:"#fff", padding:12, borderRadius:8}}>
        <div><b>Escala distancia</b>: 
          <button onClick={()=>setDistMode("real")}>Real</button>
          <button onClick={()=>setDistMode("log")}>Log</button>
          <button onClick={()=>setDistMode("fit")}>Fit</button>
        </div>
        <div><b>Tamaño</b>:
          <button onClick={()=>setSizeMode("real")}>Real</button>
          <button onClick={()=>setSizeMode("magnify")}>Magnify</button>
        </div>
      </div>

      {/* Ficha al clic */}
      {selected && (
        <div style={{position:"fixed", right:12, top:12, width:360, background:"#0b0b0f", color:"#fff", padding:16, borderRadius:12}}>
          <h3 style={{marginTop:0}}>{selected.name}</h3>
          <p><b>Tipo:</b> {selected.category}</p>
          <p><b>Radio:</b> {selected.radius_re?.toFixed(2)} R⊕</p>
          <p><b>a:</b> {selected.a_au?.toFixed(3)} AU &nbsp; 
             <b>e:</b> {selected.e?.toFixed(3)} &nbsp; 
             <b>peri:</b> {selected.peri_au?.toFixed(3)} AU &nbsp; 
             <b>afelio:</b> {selected.aphe_au?.toFixed(3)} AU</p>
          <p><b>Inclinación órbita:</b> {selected.i_deg?.toFixed(1)}° &nbsp; 
             <b>Ω:</b> {selected.Omega_deg?.toFixed(1)}°  &nbsp; 
             <b>ω:</b> {selected.omega_deg?.toFixed(1)}°</p>
          <p><b>Eje (tilt):</b> {selected.axial_tilt_deg?.toFixed(1)}° &nbsp; 
             <b>Albedo:</b> {selected.albedo?.toFixed(2)}</p>
          <p><b>T_eq:</b> {selected.eq_temp_K?.toFixed(0)} K</p>
          <button onClick={()=>setSelected(null)}>Cerrar</button>
        </div>
      )}
    </>
  );
}
