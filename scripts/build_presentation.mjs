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
 text(s,'Robustesse de CLAP au bruit\net au débruitage spectral',72,150,1130,185,60,true,'#FFFFFF');
 text(s,'Tony Touak et Nathan Domenichini',76,405,1100,50,29,false,'#FFFFFF');
 text(s,'IFT 7030 · Université Laval · 2 décembre 2026',76,470,1100,42,24,false,'#C7D8E6');
 note(s,'30 secondes. Tony. Notre question est la suivante : lorsque le bruit dégrade un enregistrement, un débruitage spectral permet-il à CLAP de mieux reconnaître l’événement sonore ? Nous comparons les mêmes sons dans trois états : originaux, bruités, puis débruités. Nous séparons volontairement deux objectifs : mieux reconstruire le signal et mieux reconnaître sa catégorie. L’expérience complète présentée porte sur des sons conservés à l’écart du réglage des paramètres.');
}
{
 const s=slide('CLAP : comparer sons et descriptions',2);
 text(s,'Un enregistrement',70,177,500,55,31,true,C.blue);
 text(s,'Encodeur audio préentraîné\nReprésentation zₐ',70,260,500,135,31);
 text(s,'50 descriptions fixes',705,177,500,55,31,true,C.orange);
 text(s,'« this is the sound of dog »\nEncodeur de texte\nReprésentation zₜ',705,260,500,150,29);
 text(s,'Classe prédite = description de similarité cosinus maximale',70,474,1120,80,32,true);
 text(s,'Checkpoint : laion/clap-htsat-unfused\nPoids conservés, aucun réentraînement sur ESC-50',70,563,1120,70,25,false,C.muted);
 text(s,'Wu et al. · arXiv:2211.06687',70,647,1120,30,18,false,C.muted);
 note(s,'55 secondes. Tony. CLAP a appris à rapprocher des sons et des descriptions textuelles dans un espace commun. Pour chaque enregistrement, nous calculons son vecteur audio. Nous le comparons aux vecteurs des cinquante descriptions candidates et choisissons la plus grande similarité cosinus. Les descriptions sont en anglais et restent strictement identiques dans toutes les conditions, même si cette présentation est en français. Nous ne réentraînons pas le modèle. Cela nous permet d’étudier le prétraitement audio tout en gardant la décision de classification inchangée. '+sourceClap+' Checkpoint : https://huggingface.co/laion/clap-htsat-unfused');
}
{
 const s=slide('Réglage et évaluation séparés',3);
 text(s,'ESC-50 : 2 000 sons de 5 secondes, 50 classes',64,165,1150,60,30,true);
 text(s,'Réglage : 100 sons équilibrés du fold 1\nÉvaluation : les 1 600 sons des folds 2 à 5',64,245,1150,105,29);
 table(s,[['Version du signal','Conditions'],['Originale','Référence de reconnaissance'],['Bruitée','Bruits blanc et rose à 20, 10 et 0 dB'],['Débruitée','Les mêmes réalisations bruitées, après traitement']],64,380,1150,230,[370,780]);
 text(s,'Graines fixées, paramètres figés avant le test · ESC-50 : Piczak (2015)',64,635,1120,32,22,false,C.muted);
 note(s,'70 secondes. Tony. ESC-50 contient cinquante classes avec quarante enregistrements par classe. Nous réservons complètement le fold 1 au développement. Pour limiter le temps de réglage, nous en prenons deux enregistrements par classe, soit cent sons. Nous comparons quatre configurations préannoncées, selon l’accuracy moyenne sur les six combinaisons bruit et SNR. Ensuite, nous évaluons une seule configuration figée sur les quatre autres folds, soit mille six cents sons et trente-deux par classe. Chaque fichier de test possède une version originale et douze versions transformées. Les comparaisons sont appariées : une version débruitée provient exactement de la version bruitée correspondante. Aucun choix de paramètres ne repose sur les résultats de test. '+sourceData+' '+own);
}
{
 const s=slide('Soustraction spectrale',4);
 text(s,'STFT du son bruité',64,175,1100,50,31,true,C.blue);
 text(s,'Estimation de la puissance du bruit à partir\nd’un segment distinct et indépendant',64,255,1100,100,31);
 text(s,'Puissance estimée = max(Pbruité − α Pbruit, β Pbruité)',64,405,1140,80,34,true);
 text(s,'Phase conservée, puis reconstruction par STFT inverse',64,520,1100,70,28);
 if(config)text(s,`Réglage développement : α = ${config.alpha}, β = ${config.beta} · principe de Boll (1979)`,64,627,1150,38,23,false,C.muted);
 note(s,'60 secondes. Tony. Nous ajoutons un bruit dont la puissance est calibrée par rapport à celle de chaque extrait. Une mise à l’échelle commune évite l’écrêtage sans modifier le SNR visé. Le profil spectral du bruit est estimé à partir d’un segment de référence généré séparément, sans consulter le signal propre. Dans le domaine STFT, alpha règle la force de la soustraction. Le plancher beta évite de mettre brutalement toutes les faibles composantes à zéro. Nous conservons la phase du signal bruité et reconstruisons avec la STFT inverse. Les quatre configurations explorées utilisent alpha égal à un ou deux et beta égal à 0,02 ou 0,05, dans le domaine de puissance. Nous supposons donc un bruit stationnaire et l’accès à une référence représentative. Référence : Boll, Suppression of Acoustic Noise in Speech Using Spectral Subtraction, IEEE TASSP, 1979, DOI 10.1109/TASSP.1979.1163209.');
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
  note(s,'95 secondes. Nathan. Voici les résultats de test, avec la même échelle verticale sur les deux graphiques. La ligne grise représente le modèle sur les enregistrements originaux. Les courbes orange correspondent au bruit seul, les bleues au même bruit suivi du débruitage. '+spoken+' Nous calculons également le macro-F1, qui donne le même poids à chaque classe. Ces comparaisons montrent que l’effet du traitement dépend de la condition. Les conclusions portent sur ce checkpoint, ces descriptions et ces deux bruits synthétiques. '+own);
 }
 {
  const s=slide('SNR et reconnaissance',6);
  const series=data.paired.map(r=>({name:`${r.noise_type==='white'?'Blanc':'Rose'} ${r.snr_db} dB`,xValues:[q(r.mean_snr_gain)],values:[q(r.delta_accuracy_pp)],marker:{symbol:r.noise_type==='white'?'circle':'diamond',size:11,fill:r.noise_type==='white'?C.blue:C.orange},dataLabels:{showSeriesName:true,position:r.noise_type==='pink'&&r.snr_db===0?'bottom':'top',textStyle:{fontSize:18,typeface:'Arial'}}}));
  const gains=data.paired.map(r=>r.mean_snr_gain);
  series.push({name:'Aucun changement',xValues:[q(Math.min(0,...gains)),q(Math.max(...gains)+.3)],values:[0,0],line:{fill:'#778594',width:1},marker:{symbol:'none'},dataLabels:{showSeriesName:false}});
  const ch=s.charts.add('scatter',{position:{left:65,top:175,width:820,height:445},series,scatterOptions:{style:'lineWithMarkers'},hasLegend:false,xAxis:{title:'Gain moyen de SNR (dB)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}},yAxis:{title:'Gain d’accuracy (points)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}}});chartStyle(ch);
  text(s,'IC 95 % du gain\nd’accuracy (points)',915,176,300,70,25,true);
  for(const [i,r]of data.paired.entries()){
   text(s,`${r.noise_type==='white'?'Blanc':'Rose'} ${r.snr_db} dB`,915,271+i*47,140,35,21,false,r.noise_type==='white'?C.blue:C.orange);
   text(s,`[${number(r.ci_low_pp)} ; ${number(r.ci_high_pp)}]`,1052,271+i*47,165,35,21);
  }
  text(s,'Bootstrap apparié\npar source originale',915,583,300,65,22,false,C.muted);
  text(s,'Chaque point compare le même ensemble de sons avant et après débruitage',65,638,1120,38,24,false,C.muted);
  const intervals=data.paired.map(r=>`${r.noise_type==='white'?'Blanc':'Rose'} à ${r.snr_db} dB : ${number(r.delta_accuracy_pp)} points, IC 95 % [${number(r.ci_low_pp)} ; ${number(r.ci_high_pp)}].`).join(' ');
  note(s,'75 secondes. Nathan. L’axe horizontal mesure le gain de SNR après traitement. L’axe vertical mesure la différence d’accuracy, en points de pourcentage. Chaque point représente une combinaison de bruit et d’intensité sur les mêmes mille six cents extraits. Un point à droite mais sous zéro signifie que la reconstruction s’améliore alors que la reconnaissance se dégrade. Les deux critères ne sont donc pas interchangeables. Les intervalles descriptifs à 95 % sont calculés par quatre mille rééchantillonnages appariés, regroupés par source originale pour respecter la dépendance entre prises. Un intervalle qui traverse zéro ne permet pas de trancher clairement sur le signe du gain.\n\nDonnées de réserve pour les questions : '+intervals+'\n\n'+own);
 }
 {
  const s=slide('Effets selon la classe sonore',7);
  const grouped=new Map();
  for(const r of data.per_class){const a=grouped.get(r.category_noisy)??[];a.push(r.delta_accuracy*100);grouped.set(r.category_noisy,a);}
  const ranked=[...grouped].map(([name,v])=>({name,value:v.reduce((a,b)=>a+b,0)/v.length})).sort((a,b)=>a.value-b.value);
  const selected=[...ranked.slice(0,5),...ranked.slice(-5)];
  const ch=s.charts.add('bar',{position:{left:70,top:175,width:1135,height:425},categories:selected.map(r=>r.name.replaceAll('_',' ')),series:[{name:'Gain moyen d’accuracy',values:selected.map(r=>q(r.value)),fill:C.blue,points:selected.map((r,idx)=>({idx,fill:r.value>=0?C.green:C.orange}))}],barOptions:{direction:'bar',grouping:'clustered'},hasLegend:false,xAxis:{tickLabelPosition:'low',textStyle:{fontSize:20,typeface:'Arial'}},yAxis:{tickLabelPosition:'low',title:'Écart débruité − bruité (points)',textStyle:{fontSize:19,typeface:'Arial'},majorGridlines:{fill:'#DFE5EA',width:1}},dataLabels:{showValue:true,numberFormatCode:'0.0',position:'outEnd',textStyle:{fontSize:18,typeface:'Arial'}}});chartStyle(ch);
  text(s,'Cinq écarts les plus faibles et cinq les plus élevés · moyenne des six conditions',64,625,1150,36,23,false,C.muted);
  note(s,'65 secondes. Nathan. Chaque classe possède trente-deux sons de test. Nous calculons son écart de reconnaissance après débruitage, puis la moyenne sur les six conditions. Les plus grands reculs concernent ici '+ranked.slice(0,2).map(r=>`${r.name.replaceAll('_',' ')} (${number(r.value)} points)`).join(' et ')+'. Les plus grands gains concernent '+ranked.slice(-2).map(r=>`${r.name.replaceAll('_',' ')} (${number(r.value)} points)`).join(' et ')+'. Cette figure sélectionne les cinq écarts les plus bas et les cinq plus hauts. Il s’agit d’une sélection descriptive des extrêmes, pas d’une preuve que ces classements se reproduiront dans un autre jeu de données. Les cent quatre-vingt-douze versions par classe correspondent seulement à trente-deux enregistrements distincts. Nous examinons ensuite deux exemples pour illustrer les changements de prédiction, sans prétendre démontrer un mécanisme causal. '+own);
 }
 {
  const s=slide('Deux exemples de prédiction',8);
  for(const [i,example]of data.examples.entries()){
   const top=165+i*240;
   text(s,`${example.outcome==='helped'?'Prédiction corrigée':'Prédiction détériorée'} : ${example.true_class.replaceAll('_',' ')} (${example.noise_type==='white'?'blanc':'rose'}, 0 dB)`,65,top,1140,42,27,true,example.outcome==='helped'?C.green:C.orange);
   s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,`outputs/final_evaluation/examples/${example.outcome}_spectrograms.png`))),contentType:'image/png',fit:'contain',position:{left:65,top:top+45,width:1140,height:175},alt:`Spectrogrammes original, bruité et débruité de ${example.filename}`});
  }
  text(s,'Exemples illustratifs à 0 dB, sélectionnés après l’analyse · écoute disponible',65,665,1120,29,21,false,C.muted);
  const cases=data.examples.map(e=>`Pour ${e.true_class.replaceAll('_',' ')}, la prédiction ${e.pred_noisy_name.replaceAll('_',' ')} devient ${e.pred_denoised_name.replaceAll('_',' ')}, avec un gain de SNR de ${number(e.snr_gain)} dB.`).join(' ');
  note(s,'85 secondes, dont au maximum 20 secondes d’écoute. Nathan. Pour ces deux exemples, le SNR augmente après traitement. '+cases+' Les trois spectrogrammes d’une même ligne utilisent une échelle commune, ce qui évite de créer visuellement une amélioration par un changement de contraste. Les fichiers audio original, bruité et débruité sont joints dans le dossier examples. Ces cas ont été choisis après analyse pour illustrer les deux issues. Ils ne remplacent pas les résultats globaux et ne démontrent pas à eux seuls un mécanisme causal. '+own);
 }
 {
  const s=slide('Conclusion et limites',9);
  const accRange=data.paired.map(r=>r.delta_accuracy_pp),snrRange=data.paired.map(r=>r.mean_snr_gain);
  text(s,`Accuracy : de ${number(Math.min(...accRange))} à ${number(Math.max(...accRange))} points\nselon la condition`,65,173,1130,120,38,true,C.blue);
  text(s,`SNR : de +${number(Math.min(...snrRange))} à +${number(Math.max(...snrRange))} dB\nLa reconnaissance reste un critère distinct`,65,327,1130,105,32);
  text(s,'Portée : un modèle, deux bruits stationnaires, une graine\nRéférence de bruit supposée disponible\nSuite : répéter les graines et tester des bruits réels',65,482,1130,140,27,false,C.muted);
  note(s,'35 secondes. Tony. Notre expérience sépare une amélioration acoustique d’une amélioration de reconnaissance et les mesure sur un ensemble de test distinct du réglage. La portée reste limitée à un checkpoint, à deux bruits stationnaires et à une graine de bruit. Nous supposons également l’accès à une référence de bruit représentative. Répéter les graines et tester des bruits réels permettront d’évaluer la stabilité et la généralisation. Nous pouvons maintenant répondre aux questions. '+own);
 }
 {
  const s=slide('Annexe : réglage sur développement',10);s.hidden=true;
  const series=data.dev_ablation.map(r=>({name:`α=${r.alpha}, β=${r.beta}`,xValues:[q(r.mean_snr_gain)],values:[q(r.delta_accuracy_pp)],marker:{symbol:'circle',size:11,fill:r.alpha===1?C.blue:C.orange},dataLabels:{showSeriesName:true,position:r.beta===.02?'bottom':'top',textStyle:{fontSize:21,typeface:'Arial'}}}));
  const ch=s.charts.add('scatter',{position:{left:70,top:175,width:1130,height:420},series,scatterOptions:{style:'marker'},hasLegend:false,xAxis:{min:2.5,max:5.5,title:'Gain moyen de SNR (dB)',textStyle:{fontSize:20,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}},yAxis:{min:-6,max:1,title:'Gain moyen d’accuracy (points)',textStyle:{fontSize:20,typeface:'Arial'},majorGridlines:{fill:'#E3E8EE',width:1}}});chartStyle(ch);
  text(s,'100 sons du fold 1 · moyenne des six conditions · aucun résultat de test utilisé',65,635,1150,35,23,false,C.muted);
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
await fs.writeFile(path.join(build,'notes.txt'),notes.map((n,i)=>`DIAPOSITIVE ${i+1}\n${n}`).join('\n\n'));
if(!layoutOnly){
 const skill='C:/Users/tonyt/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
 const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
 await finalizePresentation({workspaceDir:root,candidatePath:candidate,
  finalPath,
  pythonExecutable:'C:/Users/tonyt/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--require-native-table-slide','3'],
  explicitTotalSlideCount:10,requiredNativeChartOwnerSlides:[5,6,7,10],requiredNativeTableOwnerSlides:[3],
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
