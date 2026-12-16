export const sigmoid=z=>1/(1+Math.exp(-Math.max(-30,Math.min(30,z))));
export function linearRegression(points){const n=points.length,mx=points.reduce((s,p)=>s+p.x,0)/n,my=points.reduce((s,p)=>s+p.y,0)/n,d=points.reduce((s,p)=>s+(p.x-mx)**2,0)||1e-9,slope=points.reduce((s,p)=>s+(p.x-mx)*(p.y-my),0)/d,intercept=my-slope*mx;return{slope,intercept,mse:points.reduce((s,p)=>s+(p.y-(intercept+slope*p.x))**2,0)/n};}
export function knnPredict(points,q,k=3){const ns=points.map(p=>({...p,d:Math.hypot(p.x-q.x,p.y-q.y)})).sort((a,b)=>a.d-b.d).slice(0,k);const counts={};ns.forEach(p=>counts[p.label]=(counts[p.label]||0)+1);return{label:Object.entries(counts).sort((a,b)=>b[1]-a[1])[0][0],neighbors:ns};}
export function kmeans(points,k=3,iterations=12){let centers=Array.from({length:k},(_,i)=>({...points[Math.floor(i*points.length/k)]})),assignments=[];for(let s=0;s<iterations;s++){assignments=points.map(p=>{let b=0,d=Infinity;centers.forEach((c,i)=>{const z=(p.x-c.x)**2+(p.y-c.y)**2;if(z<d){d=z;b=i;}});return b;});centers=centers.map((c,i)=>{const a=points.filter((p,j)=>assignments[j]===i);return a.length?{x:a.reduce((s,p)=>s+p.x,0)/a.length,y:a.reduce((s,p)=>s+p.y,0)/a.length}:c;});}return{centers,assignments};}
export function makeDemoPoints(noise=0.8,count=90,seed=13){let s=seed;const r=()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296;};return Array.from({length:count},(_,i)=>{const label=i%2,cx=label?2.1:-2.1,cy=label?1.8:-1.8;return{x:cx+(r()-.5)*noise*3,y:cy+(r()-.5)*noise*3,label:label?'Class B':'Class A'};});}
export function confusion(tp,fp,fn,tn){const precision=tp/(tp+fp)||0,recall=tp/(tp+fn)||0;return{accuracy:(tp+tn)/(tp+tn+fp+fn)||0,precision,recall,f1:2*precision*recall/(precision+recall)||0,specificity:tn/(tn+fp)||0};}
export function standardize(values){const mean=values.reduce((a,b)=>a+b,0)/values.length,sd=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length)||1;return values.map(v=>(v-mean)/sd);}


// Reproducible, browser-side binary classification experiment.
// The dataset is synthetic and deterministic; all metrics are calculated on a held-out split.
export function makeClassificationData(n=180, seed=2026) {
  let state=seed; const rand=()=>{state=(1664525*state+1013904223)>>>0;return state/4294967296;};
  const normal=()=>{const u=Math.max(rand(),1e-9),v=rand();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);};
  return Array.from({length:n},(_,i)=>{const y=i%2; const center=y?1.25:-1.25; return {x1:center+normal()*1.15,x2:(y?0.95:-0.95)+normal()*1.15,y};});
}
export function stratifiedSplit(data,testFraction=.25){
  const train=[],test=[];
  for(const label of [0,1]){const group=data.filter(d=>d.y===label); const cut=Math.max(1,Math.floor(group.length*(1-testFraction))); group.forEach((d,i)=>(i<cut?train:test).push(d));}
  return {train,test};
}
const mean=(a)=>a.reduce((s,v)=>s+v,0)/(a.length||1);
const variance=(a,m=mean(a))=>mean(a.map(v=>(v-m)**2))||1e-8;
const sigmoidSafe=z=>1/(1+Math.exp(-Math.max(-30,Math.min(30,z))));
function standardizer(train){const m=[mean(train.map(d=>d.x1)),mean(train.map(d=>d.x2))],sd=[Math.sqrt(variance(train.map(d=>d.x1),m[0])),Math.sqrt(variance(train.map(d=>d.x2),m[1]))];return d=>[(d.x1-m[0])/sd[0],(d.x2-m[1])/sd[1]];}
export function fitKNN(train,test,k=5){const scale=standardizer(train),tr=train.map(d=>({...d,z:scale(d)}));return test.map(d=>{const z=scale(d),near=tr.map(t=>({...t,dist:Math.hypot(t.z[0]-z[0],t.z[1]-z[1])})).sort((a,b)=>a.dist-b.dist).slice(0,k);return near.reduce((s,v)=>s+v.y,0)>=Math.ceil(k/2)?1:0;});}
export function fitLogistic(train,test,{epochs=900,lr=.08,lambda=.02}={}){const scale=standardizer(train),X=train.map(d=>scale(d)),y=train.map(d=>d.y);let w=[0,0],b=0;for(let epoch=0;epoch<epochs;epoch++){let gw=[0,0],gb=0;X.forEach((x,i)=>{const e=sigmoidSafe(w[0]*x[0]+w[1]*x[1]+b)-y[i];gw[0]+=e*x[0];gw[1]+=e*x[1];gb+=e;});w=w.map((v,j)=>v-lr*(gw[j]/X.length+lambda*v));b-=lr*gb/X.length;}return test.map(d=>sigmoidSafe(w[0]*scale(d)[0]+w[1]*scale(d)[1]+b)>=.5?1:0);}
export function fitGaussianNB(train,test){const stats=[0,1].map(c=>{const g=train.filter(d=>d.y===c);return {prior:g.length/train.length,mu:[mean(g.map(d=>d.x1)),mean(g.map(d=>d.x2))],v:[variance(g.map(d=>d.x1)),variance(g.map(d=>d.x2))]};});return test.map(d=>{const score=s=>Math.log(s.prior)-.5*s.mu.reduce((acc,m,j)=>acc+Math.log(2*Math.PI*s.v[j])+(d[['x1','x2'][j]]-m)**2/s.v[j],0);return score(stats[1])>score(stats[0])?1:0;});}
export function fitDecisionStump(train,test){let best={gini:Infinity,feature:'x1',threshold:0,left:0};for(const feature of ['x1','x2']){const values=[...new Set(train.map(d=>d[feature]))].sort((a,b)=>a-b);for(let i=1;i<values.length;i++){const threshold=(values[i-1]+values[i])/2,left=train.filter(d=>d[feature]<=threshold),right=train.filter(d=>d[feature]>threshold);const impurity=g=>{if(!g.length)return 0;const p=g.filter(d=>d.y===1).length/g.length;return 2*p*(1-p);};const weighted=(left.length*impurity(left)+right.length*impurity(right))/train.length;if(weighted<best.gini)best={gini:weighted,feature,threshold,left:left.filter(d=>d.y===1).length>=left.length/2?1:0,right:right.filter(d=>d.y===1).length>=right.length/2?1:0};}}return test.map(d=>d[best.feature]<=best.threshold?best.left:best.right);}
export function classificationMetrics(actual,pred){let tp=0,tn=0,fp=0,fn=0;actual.forEach((y,i)=>{if(y===1&&pred[i]===1)tp++;else if(y===0&&pred[i]===0)tn++;else if(pred[i]===1)fp++;else fn++;});const div=(a,b)=>b?a/b:0,precision=div(tp,tp+fp),recall=div(tp,tp+fn);return {accuracy:div(tp+tn,actual.length),precision,recall,f1:div(2*precision*recall,precision+recall),tp,tn,fp,fn};}
export function runClassificationBench({k=5,testFraction=.25}={}){const data=makeClassificationData(),{train,test}=stratifiedSplit(data,testFraction),actual=test.map(d=>d.y);const models=[['k-Nearest Neighbors',fitKNN(train,test,k)],['Logistic Regression',fitLogistic(train,test)],['Gaussian Naive Bayes',fitGaussianNB(train,test)],['Decision Stump',fitDecisionStump(train,test)]];return {data,train,test,results:models.map(([name,pred])=>({name,pred,metrics:classificationMetrics(actual,pred)}))};}
