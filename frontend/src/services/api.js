const API=import.meta.env.VITE_API_BASE_URL||'http://127.0.0.1:8000';
async function request(path,options){let r;try{r=await fetch(`${API}${path}`,options)}catch{throw Error('Cannot reach ChurnGuard API. Start the backend or check VITE_API_BASE_URL.')}const j=await r.json().catch(()=>({}));if(!r.ok)throw Error(j.detail||`Request failed (${r.status})`);return j}
export const getAnalytics=()=>request('/analytics');
export const predictCustomer=data=>request('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
export async function predictBulk(file){const f=new FormData();f.append('file',file);return request('/predict/bulk',{method:'POST',body:f})}
export const getRetentionRecords=()=>request('/retention/records');
export const createRetentionRecord=data=>request('/retention/records',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
export const updateRetentionOutcome=(id,outcome)=>request(`/retention/records/${id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({outcome})});
