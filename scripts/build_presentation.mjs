import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

// Use the supplied primary runtime, without adding another presentation library.
const runtime = process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES
  ?? 'C:/Users/tonyt/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const {Presentation, PresentationFile, FileBlob} = await import(pathToFileURL(path.join(runtime,'@oai/artifact-tool/dist/artifact_tool.mjs')));
const root = process.cwd();
const build = path.join(root,'tmp/presentation_build');
const output = path.join(root,'outputs/presentation');
const revision=process.argv.find(a=>a.startsWith('--revision='))?.split('=')[1];
const suffix=revision?'_v'+revision:'';
const finalPath=path.join(output,'CLAP_presentation_2_decembre'+suffix+'.pptx');
await fs.mkdir(build,{recursive:true});
await fs.mkdir(output,{recursive:true});
const layoutOnly = process.argv.includes('--layout-only');
const data = layoutOnly ? null : JSON.parse(await fs.readFile('outputs/final_evaluation/presentation_data.json','utf8'));
const config = layoutOnly ? null : JSON.parse(await fs.readFile('outputs/final_evaluation/best_denoising_config.json','utf8'));
if(data)data.paired.sort((a,b)=>(a.noise_type==='white'?0:1)-(b.noise_type==='white'?0:1)||b.snr_db-a.snr_db);
const P = Presentation.create({slideSize:{width:1280,height:720}});
P.theme.defaultFont='Arial';
const C={ink:'#14283F',muted:'#526174',blue:'#126C9C',orange:'#C35E28',green:'#25755B',paper:'#FFFFFF'};
const sourceClap='Wu et al., Large-scale Contrastive Language-Audio Pretraining, arXiv:2211.06687. https://arxiv.org/abs/2211.06687';
const sourceData='Piczak, ESC-50 (2015). https://github.com/karolpiczak/ESC-50';
const own='Source des résultats : outputs/final_evaluation/detailed_predictions.csv et summary_metrics.csv. Paramètres figés dans best_denoising_config.json.';
const notes=[];
function text(s,value,x,y,w,h,size=28,bold=false,color=C.ink){
 const shape=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 shape.text=value;shape.text.style={fontSize:size,typeface:'Arial',bold,color};return shape;
}
function box(s,x,y,w,h,fill,line='none'){
 return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:line,width:line==='none'?0:1}});
}
function wave(s,x,y,w,h,color,noise=false){
 for(let i=0;i<120;i++){
  const t=i/119, envelope=Math.sin(Math.PI*t)**1.5;
  const a=noise?(Math.sin(i*17.3)+Math.cos(i*9.7))*.38:Math.sin(i*.65)*Math.cos(i*.09);
  const v=Math.max(2,Math.abs(a)*h*envelope);
  box(s,x+t*w,y-v/2,2.5,v,color);
 }
}
function slide(title,n){
 const s=P.slides.add();s.background.fill=C.paper;
 text(s,title,64,42,1150,105,44,true);
 text(s,`${n}`,1175,677,45,25,17,false,C.muted);return s;
}
function note(s,value){s.speakerNotes.text=value;notes.push(value);}
function table(s,values,x,y,width,height,widths){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,values,columnWidths:widths});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?C.ink:'#FFFFFF';
  cell.text.style={fontSize:r===0?23:24,typeface:'Arial',color:r===0?'#FFFFFF':C.ink,bold:r===0};
 }
 return t;
}
function chartStyle(chart,hasTitle=false){
 if(hasTitle){chart.titleTextStyle.typeface='Arial';chart.titleTextStyle.fontSize=25;chart.titleTextStyle.fill=C.ink;}
 chart.legend={position:'bottom',textStyle:{typeface:'Arial',fontSize:18,fill:C.ink}};
}
const percent=n=>(n*100).toFixed(1).replace('.',',')+' %';
const number=n=>n.toFixed(1).replace('.',',');
const q=n=>Number(n.toFixed(6));

{
 const s=P.slides.add();s.background.fill=C.ink;
 // Decorative, deterministic signal traces, deliberately away from the title.
 wave(s,735,120,465,170,'#23405A',true);

 text(s,'SON ORIGINAL',82,580,220,26,15,true,'#99B9D0');
 text(s,'BRUITÉ',430,580,220,26,15,true,'#D99468');
 text(s,'DÉBRUITÉ',780,580,220,26,15,true,'#74B8C8');
 wave(s,82,640,280,65,'#5689A5');wave(s,430,640,280,65,'#A66A47',true);wave(s,780,640,280,65,'#5599AE');
 text(s,'Robustesse de CLAP au bruit\net au débruitage spectral',72,170,1130,185,56,true,'#FFFFFF');
 text(s,'Tony Touak et Nathan Domenichini',76,405,1100,50,29,false,'#FFFFFF');
 text(s,'IFT 7030 · Université Laval · 2 décembre 2026',76,470,1100,42,24,false,'#C7D8E6');
 note(s,'30 secondes. Tony. Notre question est la suivante : lorsque le bruit dégrade un enregistrement, un débruitage spectral permet-il à CLAP de mieux reconnaître l’événement sonore ? Nous comparons les mêmes sons dans trois états : originaux, bruités, puis débruités. Nous séparons volontairement deux objectifs : mieux reconstruire le signal et mieux reconnaître sa catégorie. L’expérience complète présentée porte sur des sons conservés à l’écart du réglage des paramètres.');
}
{
 const s=slide('CLAP : du son à la classe prédite',2);
 box(s,850,155,360,460,'#EDF3F7');
 text(s,'Configuration commune',872,177,320,40,24,true);
 text(s,'• Modèle : CLAP HTSAT\n  laion/clap-htsat-unfused\n\n• Poids : préentraînés, fixes\n\n• Réentraînement : aucun\n\n• Classes : 50\n\n• Descriptions : anglais, fixes',872,235,315,365,22);
 text(s,'Exemple : un aboiement',65,155,745,40,26,true,C.blue);
 box(s,65,215,320,150,'#EDF5FA');
 text(s,'Extrait audio (5 s)',80,230,290,32,22,true,C.blue);
 wave(s,85,294,270,45,C.blue);
 text(s,'Encodeur audio  →  zₐ',80,332,290,30,21);
 box(s,435,215,365,150,'#FCF1E9');
 text(s,'50 descriptions candidates',450,230,330,32,22,true,C.orange);
 text(s,'« this is the sound of dog »\nEncodeur de texte  →  zₜ,chien',450,280,330,70,21);
 text(s,'Similarité cosinus audio / texte',65,388,750,35,24,true);
 text(s,'sᶜ = cos(zₐ, zₜ,ᶜ) = (zₐ · zₜ,ᶜ) / (‖zₐ‖ ‖zₜ,ᶜ‖)',65,439,755,52,26,true,C.blue);
 text(s,'Sélection : maximum des 50 scores',65,503,755,35,24);
 text(s,'Scores fictifs : chien 0,80   pluie 0,25   moteur 0,10',65,555,755,35,24);
 text(s,'Classe prédite : chien',65,602,755,38,24,false,C.green);
 note(s,'60 secondes. Tony. CLAP transforme les sons et les descriptions textuelles en vecteurs dans un même espace. Prenons un aboiement. L’encodeur audio produit son vecteur, tandis que l’encodeur de texte produit ceux des cinquante descriptions candidates. On calcule ensuite leur similarité cosinus : le produit scalaire divisé par le produit des normes. On retient la description qui obtient le score maximal. Dans cet exemple fictif, chien obtient 0,80 et devient la classe prédite. Ces scores ne sont pas des probabilités. Dans toute l’expérience, nous gardons le même modèle préentraîné, les mêmes poids et les mêmes descriptions en anglais. Nous modifions uniquement le signal audio. Des travaux comme ceux de Vo et ses collègues corrigent les scores avec des descriptions conditionnées par le bruit. Notre étude intervient avant CLAP, sur le signal, sans proposer une nouvelle méthode.\n\nRéserve pour les questions : nous ne comparons pas expérimentalement notre méthode à DAS et ne revendiquons aucune supériorité. Vo, Zaheer et Park, Drift-Augmented Scoring, 2026, https://arxiv.org/abs/2606.04844\n\nRéférences, à ne pas lire à voix haute : '+sourceClap+' Checkpoint : https://huggingface.co/laion/clap-htsat-unfused');

}
{
 const s=slide('Données et protocole expérimental',3);
 box(s,64,160,490,440,'#EDF3F7');
 text(s,'Données : ESC-50',84,178,450,40,29,true,C.blue);
 text(s,'2 000 extraits de 5 secondes\n50 classes, 40 sons par classe',84,235,445,75,25);
 text(s,'Développement : fold 1',84,332,445,36,25,true);
 text(s,'100 sons, soit 2 par classe\nChoix parmi 4 configurations',84,377,445,68,23);
 text(s,'Test : folds 2 à 5',84,474,445,36,25,true);
 text(s,'1 600 sons, soit 32 par classe\nParamètres figés avant le test',84,519,445,68,23);
 text(s,'Configurations évaluées',590,177,625,42,29,true,C.orange);
 table(s,[['Signal','Conditions'],['Original','Sans bruit ajouté'],['Bruité','Blanc / rose × 20 / 10 / 0 dB'],['Débruité','Les 6 mêmes signaux traités']],590,235,625,200,[170,455]);
 text(s,'13 versions par son\n20 800 prédictions de test',84,620,470,65,24,true,C.blue);
 text(s,'• Blanc : puissance uniforme par hertz',590,460,625,36,23);
 text(s,'• Rose : densité en 1/f, basses renforcées',590,510,625,36,23);
 text(s,'• SNR = 10 log₁₀(Psignal / Pbruit)',590,560,625,36,23);
 text(s,'  0 dB : puissances égales\n  20 dB : signal 100 fois plus puissant',590,610,625,65,23);
 note(s,'80 secondes. Tony. ESC-50 contient deux mille sons de cinq secondes, répartis en cinquante classes. Nous utilisons cent sons équilibrés du fold 1 pour choisir les paramètres, puis nous les figeons avant de tester les mille six cents sons des folds 2 à 5. Nous comparons deux bruits synthétiques. Le bruit blanc répartit sa puissance uniformément par hertz. Le bruit rose possède une densité spectrale en un sur f : il concentre davantage sa puissance dans les basses fréquences. Nous réglons leur intensité avec le SNR, le rapport de puissance entre le signal et le bruit. Plus le SNR est faible, plus le bruit est fort relativement au signal. À zéro dB, leurs puissances sont égales. À vingt dB, celle du signal est cent fois supérieure. Pour chaque son, on évalue l’original, six versions bruitées et les six mêmes versions débruitées, soit vingt mille huit cents prédictions de test. Les comparaisons portent exactement sur les mêmes sons et les mêmes réalisations bruitées. Aucun paramètre n’est choisi à partir des résultats de test.\n\nRéférences, hors texte oral : '+sourceData+' '+own);

}
{
 const s=slide('Soustraction spectrale',4);
 text(s,'1. STFT du son bruité',65,160,540,40,27,true,C.blue);
 text(s,'Estimation du bruit avec un segment\ndistinct et indépendant',65,215,550,72,24);
 text(s,'2. Soustraction de puissance',665,160,550,40,27,true,C.blue);
 text(s,'P̂ = max(Pbruité − α Pbruit, β Pbruité)',665,218,550,60,26,true);
 text(s,'3. Phase conservée, puis STFT inverse pour reconstruire le son',65,310,1150,40,25);
 box(s,65,380,1150,225,'#EDF3F7');
 text(s,'Exemple pédagogique : une case temps-fréquence',85,397,1100,35,25,true);
 text(s,'Signal bruité\n10 unités de puissance',85,455,330,78,25,true,C.blue);
 text(s,'Bruit estimé\n4 unités de puissance',475,455,350,78,25,true,C.orange);
 text(s,'α = 1       β = 0,05',880,455,310,40,25,true);
 text(s,'Puissance conservée : max(10 − 1 × 4, 0,05 × 10) = 6',85,548,1090,45,29,true,C.green);
 text(s,'α règle la soustraction. β impose un plancher de puissance.',65,625,1150,35,24);
 note(s,'60 secondes. Tony. Nous ajoutons un bruit dont la puissance est calibrée par rapport à celle de chaque extrait. Une mise à l’échelle commune évite l’écrêtage sans modifier le SNR visé. Le profil spectral du bruit est estimé à partir d’un segment de référence généré séparément, sans consulter le signal propre. Dans le domaine STFT, alpha règle la force de la soustraction. Le plancher beta évite de mettre brutalement toutes les faibles composantes à zéro. Dans l’exemple pédagogique, une case contient une puissance de dix, dont quatre estimées comme bruit. Avec alpha égal à un, il reste six. Le plancher vaut 0,5 et ne s’active donc pas ici. Nous conservons la phase du signal bruité et reconstruisons avec la STFT inverse. Les quatre configurations explorées utilisent alpha égal à un ou deux et beta égal à 0,02 ou 0,05, dans le domaine de puissance. Nous supposons donc un bruit stationnaire et l’accès à une référence représentative. Détails techniques pour les questions, à ne pas lire systématiquement : STFT du débruiteur avec fenêtre Hann de 1 024 échantillons, pas de 256 échantillons, soit 75 % de recouvrement. Le profil de bruit est la moyenne temporelle des puissances de la STFT de la référence indépendante. Pour chaque fréquence k et trame m : P_est(k,m) = max(|Y(k,m)|² − alpha P_bruit(k), beta |Y(k,m)|²). On prend la racine pour retrouver le module, puis on réutilise la phase bruitée. Ces paramètres concernent notre débruiteur, pas le frontal interne de CLAP. Référence : Boll, Suppression of Acoustic Noise in Speech Using Spectral Subtraction, IEEE TASSP, 1979, DOI 10.1109/TASSP.1979.1163209.');
}

if(data){
 const clean=data.summary.find(r=>r.condition==='clean');
 {
  const s=slide('Reconnaissance sur 1 600 sons de test',5);
  for(const [i,noise]of ['white','pink'].entries()){
   const series=['noisy','denoised'].map((condition,k)=>({name:k===0?'Bruité':'Débruité',values:[20,10,0].map(snr=>q(data.summary.find(r=>r.noise_type===noise&&r.condition===condition&&r.snr_db===snr).accuracy)),line:{fill:k===0?C.orange:C.blue,width:3},marker:{symbol:k===0?'circle':'square',size:8,fill:k===0?C.orange:C.blue}}));
   series.push({name:'Original',values:[clean.accuracy,clean.accuracy,clean.accuracy],line:{fill:'#778594',width:2},marker:{symbol:'none'}});
   const ch=s.charts.add('line',{position:{left:60+i*590,top:175,width:565,height:410},title:noise==='white'?'Bruit blanc':'Bruit rose',categories:['20 dB','10 dB','0 dB'],series,hasLegend:true,xAxis:{textStyle:{fontSize:21,typeface:'Arial'}},yAxis:{min:0,max:1,majorUnit:.2,numberFormatCode:'0%',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#DFE5EA',width:1}},chartFill:'#FFFFFF'});chartStyle(ch,true);
  }
  text(s,`Original : accuracy ${percent(clean.accuracy)} · macro-F1 ${number(clean.macro_f1*100)} %`,64,625,1150,38,25,true);
  const spoken=data.paired.map(r=>`Avec le bruit ${r.noise_type==='white'?'blanc':'rose'} à ${r.snr_db} dB, l’accuracy passe de ${percent(r.accuracy_noisy)} à ${percent(r.accuracy_denoised)}.`).join(' ');
  note(s,'60 secondes. Nathan. Les deux graphiques montrent l’accuracy, avec la même échelle. La ligne grise donne la référence sur les sons originaux : 85,1 %. En allant de vingt à zéro dB, le bruit devient plus fort et la reconnaissance se dégrade. En orange, on voit les sons bruités. En bleu, les mêmes sons après débruitage. Le gain le plus visible se situe en bruit blanc à zéro dB. Pour le bruit rose, le traitement n’apporte pas de hausse de l’accuracy dans les conditions testées. Le macro-F1 sur les originaux est de 83,4 %. Le tableau suivant permet de préciser les différences et leur incertitude, sans devoir lire chaque point des courbes.\n\nSources, à ne pas lire à voix haute : '+own);

 }
 {
  const s=slide('Résultats : les six conditions de test',6);
  text(s,'Référence originale : accuracy 85,1 %',65,155,1150,40,26,true,C.blue);
  const rows=[['Bruit','SNR ajouté','Bruité','Débruité','Écart (pts)','IC 95 % (pts)','Gain SNR']];
  for(const r of data.paired)rows.push([r.noise_type==='white'?'Blanc':'Rose',`${r.snr_db} dB`,percent(r.accuracy_noisy),percent(r.accuracy_denoised),`${r.delta_accuracy_pp>0?'+':''}${number(r.delta_accuracy_pp)}`,`[${number(r.ci_low_pp)} ; ${number(r.ci_high_pp)}]`,`+${number(r.mean_snr_gain)} dB`]);
  const t=table(s,rows,65,225,1150,350,[110,145,145,145,155,240,210]);
  for(let r=0;r<7;r++)for(let c=0;c<7;c++)t.getCell(r,c).text.style={fontSize:21,typeface:'Arial',color:r===0?'#FFFFFF':C.ink,bold:r===0};
  text(s,'Blanc 0 dB : gain net. Rose 20 dB : recul net.',65,603,1150,36,24,true);
  text(s,'Quatre autres conditions : IC incluant zéro, signe du gain incertain.',65,650,1150,36,24);
  note(s,'50 secondes. Nathan. Ce tableau rassemble les résultats exacts arrondis à un chiffre après la virgule. Les colonnes Bruité et Débruité sont des accuracies. L’écart est leur différence en points de pourcentage. La dernière colonne mesure le gain de SNR. Pour le bruit blanc à zéro dB, le traitement récupère 5,4 points, mais les 64 % restent bien inférieurs aux 85,1 % sur les sons originaux. Pour le bruit rose à vingt dB, il fait perdre 1,7 point. Les intervalles descriptifs à 95 % excluent zéro pour ces deux conditions. Les quatre autres incluent zéro : leur signe reste incertain. Bootstrap apparié par source originale, 4 000 tirages, sans correction pour comparaisons multiples. '+own);
 }
 {
  const s=slide('SNR et reconnaissance',7);
  const series=data.paired.map(r=>({name:`${r.noise_type==='white'?'Blanc':'Rose'} ${r.snr_db} dB`,xValues:[q(r.mean_snr_gain)],values:[q(r.delta_accuracy_pp)],marker:{symbol:r.noise_type==='white'?'circle':'diamond',size:11,fill:r.noise_type==='white'?C.blue:C.orange},dataLabels:{showSeriesName:true,position:r.noise_type==='white'&&r.snr_db===20?'right':r.noise_type==='pink'&&r.snr_db===0?'bottom':'top',textStyle:{fontSize:18,typeface:'Arial'}}}));
  const gains=data.paired.map(r=>r.mean_snr_gain);
  series.push({name:'Aucun changement',xValues:[q(Math.min(0,...gains)),q(Math.max(...gains)+.3)],values:[0,0],line:{fill:'#778594',width:1},marker:{symbol:'none'},dataLabels:{showSeriesName:false}});
  const ch=s.charts.add('scatter',{position:{left:65,top:175,width:820,height:445},series,scatterOptions:{style:'lineWithMarkers'},hasLegend:false,xAxis:{title:'Gain moyen de SNR (dB)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}},yAxis:{title:'Gain d’accuracy (points)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}}});chartStyle(ch);
  text(s,'IC 95 % du gain\nd’accuracy (points)',915,176,300,70,25,true);
  for(const [i,r]of data.paired.entries()){
   text(s,`${r.noise_type==='white'?'Blanc':'Rose'} ${r.snr_db} dB`,915,271+i*47,140,35,21,false,r.noise_type==='white'?C.blue:C.orange);
   text(s,`[${number(r.ci_low_pp)} ; ${number(r.ci_high_pp)}]`,1052,271+i*47,165,35,21);
  }
  text(s,'Bootstrap apparié\npar source originale',915,583,300,65,22,false,C.muted);
  const intervals=data.paired.map(r=>`${r.noise_type==='white'?'Blanc':'Rose'} à ${r.snr_db} dB : ${number(r.delta_accuracy_pp)} points, IC 95 % [${number(r.ci_low_pp)} ; ${number(r.ci_high_pp)}].`).join(' ');
  note(s,'60 secondes. Nathan. L’axe horizontal mesure le gain de SNR après traitement. L’axe vertical mesure la différence d’accuracy, en points de pourcentage. Chaque point représente une combinaison de bruit et d’intensité sur les mêmes mille six cents extraits. Un point à droite mais sous zéro signifie que la reconstruction s’améliore alors que la reconnaissance se dégrade. Les deux critères ne sont donc pas interchangeables. Les intervalles descriptifs à 95 % sont calculés par quatre mille rééchantillonnages appariés, regroupés par source originale pour respecter la dépendance entre prises. Un intervalle qui traverse zéro ne permet pas de trancher clairement sur le signe du gain.\n\nDonnées de réserve pour les questions : '+intervals+'\n\n'+own);
 }
 {
  const s=slide('Effets selon la classe sonore',8);
  const grouped=new Map();
  for(const r of data.per_class){const a=grouped.get(r.category_noisy)??[];a.push(r.delta_accuracy*100);grouped.set(r.category_noisy,a);}
  const ranked=[...grouped].map(([name,v])=>({name,value:v.reduce((a,b)=>a+b,0)/v.length})).sort((a,b)=>a.value-b.value);
  const selected=[...ranked.slice(0,5),...ranked.slice(-5)];
  const ch=s.charts.add('bar',{position:{left:70,top:175,width:1135,height:425},categories:selected.map(r=>r.name.replaceAll('_',' ')),series:[{name:'Gain moyen d’accuracy',values:selected.map(r=>q(r.value)),fill:C.blue,points:selected.map((r,idx)=>({idx,fill:r.value>=0?C.green:C.orange}))}],barOptions:{direction:'bar',grouping:'clustered'},hasLegend:false,xAxis:{tickLabelPosition:'low',textStyle:{fontSize:20,typeface:'Arial'}},yAxis:{tickLabelPosition:'low',title:'Écart débruité − bruité (points)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#DFE5EA',width:1}},dataLabels:{showValue:true,numberFormatCode:'0.0',position:'outEnd',textStyle:{fontSize:18,typeface:'Arial'}}});chartStyle(ch);
  note(s,'50 secondes. Nathan. Chaque classe possède trente-deux sons de test. Nous calculons son écart de reconnaissance après débruitage, puis la moyenne sur les six conditions. Les plus grands reculs concernent ici '+ranked.slice(0,2).map(r=>`${r.name.replaceAll('_',' ')} (${number(r.value)} points)`).join(' et ')+'. Les plus grands gains concernent '+ranked.slice(-2).map(r=>`${r.name.replaceAll('_',' ')} (${number(r.value)} points)`).join(' et ')+'. Cette figure sélectionne les cinq écarts les plus bas et les cinq plus hauts. Il s’agit d’une sélection descriptive des extrêmes, pas d’une preuve que ces classements se reproduiront dans un autre jeu de données. Les cent quatre-vingt-douze versions par classe correspondent seulement à trente-deux enregistrements distincts. Nous examinons ensuite deux exemples pour illustrer les changements de prédiction, sans prétendre démontrer un mécanisme causal. '+own);
 }
 {
  const s=slide('Deux exemples de prédiction',9);
  for(const [i,example]of data.examples.entries()){
   const top=165+i*240;
   text(s,`${example.outcome==='helped'?'Prédiction corrigée':'Prédiction détériorée'} : ${example.true_class.replaceAll('_',' ')} (${example.noise_type==='white'?'blanc':'rose'}, 0 dB)`,65,top,1140,42,27,true,example.outcome==='helped'?C.green:C.orange);
   s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,`outputs/final_evaluation/examples/${example.outcome}_spectrograms.png`))),contentType:'image/png',fit:'contain',position:{left:65,top:top+45,width:1140,height:175},alt:`Spectrogrammes original, bruité et débruité de ${example.filename}`});
  }
  const cases=data.examples.map(e=>`Pour ${e.true_class.replaceAll('_',' ')}, la prédiction ${e.pred_noisy_name.replaceAll('_',' ')} devient ${e.pred_denoised_name.replaceAll('_',' ')}, avec un gain de SNR de ${number(e.snr_gain)} dB.`).join(' ');
  note(s,'65 secondes, dont au maximum 20 secondes d’écoute. Nathan. Pour ces deux exemples, le SNR augmente après traitement. '+cases+' Les trois spectrogrammes d’une même ligne utilisent une échelle commune, ce qui évite de créer visuellement une amélioration par un changement de contraste. Les fichiers audio original, bruité et débruité sont joints dans le dossier examples. Ces cas ont été choisis après analyse pour illustrer les deux issues. Ils ne remplacent pas les résultats globaux et ne démontrent pas à eux seuls un mécanisme causal. '+own);
 }
 {
  const s=slide('Conclusion et limites',10);
  text(s,'Ce que l’on retient',65,165,700,45,30,true,C.blue);
  text(s,'• SNR amélioré dans les 6 conditions\n  Reconnaissance améliorée seulement dans 2',65,240,710,80,24);
  text(s,'• Bruit blanc fort : récupération partielle\n  Le score reste inférieur à celui du son original',65,345,710,80,24);
  text(s,'• Bruit rose faible : traitement défavorable\n  SNR amélioré, mais davantage d’erreurs',65,450,710,80,24);
  text(s,'• Effet variable selon la classe\n  Mécanisme acoustique encore à expliquer',65,555,710,80,24);
  box(s,810,160,405,490,'#EDF3F7');
  text(s,'Limites et suites',835,180,355,45,30,true);
  text(s,'• Une méthode, un checkpoint\n\n• Deux bruits synthétiques\n  Une seule graine de bruit\n\n• Référence de bruit disponible\n\n• À compléter : autres graines,\n  bruits réels, autre méthode',835,250,355,380,24);
  note(s,'55 secondes. Tony. Notre réponse est nuancée : améliorer la reconstruction ne garantit pas une meilleure classification. Le débruitage augmente le SNR dans les six conditions, mais l’accuracy augmente seulement dans deux, et l’intervalle exclut zéro pour une seule de ces deux hausses. Face au bruit blanc fort, il récupère une partie des performances perdues sans revenir au niveau original. Face au bruit rose faible, il dégrade la reconnaissance. Les effets varient aussi selon les classes. Nous soupçonnons une modification des indices acoustiques utiles, mais les exemples ne démontrent pas ce mécanisme. La portée reste limitée à une méthode, un checkpoint, deux bruits stationnaires synthétiques et une graine. Nous supposons une référence de bruit représentative. Les prochaines étapes sont de répéter les graines, tester des bruits réels et comparer une autre méthode. '+own);

 }
 {
  const s=slide('Annexe : réglage sur développement',11);s.hidden=true;
  const series=data.dev_ablation.map(r=>({name:`α=${r.alpha}, β=${r.beta}`,xValues:[q(r.mean_snr_gain)],values:[q(r.delta_accuracy_pp)],marker:{symbol:'circle',size:11,fill:r.alpha===1?C.blue:C.orange},dataLabels:{showSeriesName:true,position:r.beta===.02?'bottom':'top',textStyle:{fontSize:21,typeface:'Arial'}}}));
  const ch=s.charts.add('scatter',{position:{left:70,top:175,width:1130,height:420},series,scatterOptions:{style:'marker'},hasLegend:false,xAxis:{min:2.5,max:5.5,title:'Gain moyen de SNR (dB)',textStyle:{fontSize:20,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}},yAxis:{min:-6,max:1,title:'Gain moyen d’accuracy (points)',textStyle:{fontSize:20,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}}});chartStyle(ch);
  note(s,'Annexe, hors des dix minutes d’exposé. Cette figure porte uniquement sur le développement. Chaque point agrège les six conditions de bruit pour une des quatre configurations préannoncées. Augmenter la force de la soustraction améliore ici davantage le SNR, mais peut dégrader l’accuracy. La sélection suit l’accuracy moyenne et ne maximise pas le SNR. Source : outputs/final_evaluation/dev_ablation_summary.csv.');
 }
}

for(const [i,s]of P.slides.items.entries()){
 const png=await P.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,`slide_${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:'layout'});await fs.writeFile(path.join(build,`slide_${i+1}.layout.json`),await layout.text());
}
const candidate=path.join(build,layoutOnly?'layout_test.pptx':'candidate'+suffix+'.pptx');
await(await PresentationFile.exportPptx(P)).save(candidate);
await fs.writeFile(path.join(build,'notes.txt'),'NOTES ORALES — 10 SLIDES ET 1 ANNEXE\n\nDurée cible : 9 min 30, dont 20 secondes d’écoute au maximum.\nTony : slides 1 à 4 et 10. Nathan : slides 5 à 9.\nSlide 11 : annexe pour les questions. Références et données de réserve : ne pas lire à voix haute.\nDurées indicatives, à valider en répétition.\n\n'+notes.map((n,i)=>`DIAPOSITIVE ${i+1}\n${n}`).join('\n\n'));
if(!layoutOnly){
 const skill='C:/Users/tonyt/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
 const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
 await finalizePresentation({workspaceDir:root,candidatePath:candidate,
  finalPath,
  pythonExecutable:'C:/Users/tonyt/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--require-native-table-slide','3','--require-native-table-slide','6'],
  explicitTotalSlideCount:11,requiredNativeChartOwnerSlides:[5,7,8,11],requiredNativeTableOwnerSlides:[3,6],
  materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial']},
  verifyArtifactToolImport:true,receiptPath:path.join(build,'validation'+suffix+'.json')});
 const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
 for(const [i,s]of finalDeck.slides.items.entries()){
  const png=await finalDeck.export({slide:s,format:'png',scale:2});
  await fs.writeFile(path.join(build,`final_${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 }
 await fs.copyFile(path.join(build,'notes.txt'),path.join(output,'Notes_orales.txt'));
}
console.log(`Built ${P.slides.items.length} slides: ${candidate}`);

