// Exercise the embedded replay with a minimal DOM substitute under Node 20+.
const assert = require('node:assert/strict');
const elements = {};
const mock = () => ({
 children: [], classList:{toggle(){}}, getContext(){return {fillRect(){}}},
 replaceChildren(){this.children=[]},append(b){this.children.push(b)},click(){}
});
const document = {getElementById(id){return elements[id]??=mock()},createElement:mock};
document.getElementById('budget').value=20;
document.getElementById('policy').value='support';
const page=require('node:fs').readFileSync('ReviewLab.html','utf8');
const code=page.split('<script>')[1].split('</script>')[0];
require('node:vm').runInNewContext(code+`
assert.match($('stats').innerHTML,/87 \\/ 98/);
$('choices').children[1].onclick();
assert.equal(answers.size,1);
$('save').onclick();
$('next').onclick();assert.equal(pos,1);
$('prev').onclick();assert.equal(pos,0);
for(mode of Object.keys(data))for(const k of Object.keys(methods)){
 $('policy').value=k;
 for(let i=5;i<=50;i+=5){
  $('budget').value=i; render();
  assert.equal(queue.length, 540*i/100);
  assert.ok(!$('chart').innerHTML.includes('NaN'));
 }
}
`,{document,assert,Blob,URL,setTimeout});
