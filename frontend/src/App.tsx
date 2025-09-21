import { useState } from "react";
import axios from "axios";
import { System3D } from "./components/System3D";

export default function App() {
  const [scene, setScene] = useState<any>(null);
  const [api] = useState("http://127.0.0.1:8000");

  const onUpload = async (file: File) => {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", "auto");
  try {
    const r = await axios.post(`${api}/upload`, form, { headers:{ "Content-Type":"multipart/form-data" } });
    setScene(r.data);
  } catch (err:any) {
    alert("Error al subir: " + (err.response?.data?.detail || err.message));
    console.error(err);
  }
};


  const onPickExample = async () => {
    const r = await axios.get(`${api}/system/by-name`, { params: { name: "Kepler-10" }});
    setScene(r.data);
  };

  return (
    <div style={{height:"100vh", background:"#000"}}>
      <div style={{position:"fixed", zIndex:10, left:12, bottom:12, background:"#111c", color:"#fff", padding:12, borderRadius:8}}>
        <input type="file" accept=".csv,.json" onChange={e=>e.target.files && onUpload(e.target.files[0])} />
        <button onClick={onPickExample} style={{marginLeft:8}}>Ejemplo Kepler-10</button>
      </div>
      {scene ? <System3D scene={scene} /> : (
        <div style={{color:"#fff", position:"absolute", top:"40%", width:"100%", textAlign:"center"}}>
          <h1>Sube un dataset o carga un ejemplo</h1>
        </div>
      )}
    </div>
  );
}
