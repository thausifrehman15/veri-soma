// Isolated browser-script state tests: no network, camera or model is opened.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[2], 'utf8');
const images = [], paints = [], fields = {};
let now = 0;
const ctx = {
  clearRect() { paints.length = 0; },
  drawImage(image) { paints.length = 0; paints.push(['image', image.src]); },
  strokeRect(...box) { paints.push(['box', ...box]); },
  fillRect(...box) { paints.push(['shade', this.fillStyle, ...box]); },
  beginPath() {this.points=[];},
  moveTo(...point) {this.points.push(point);},
  lineTo(...point) {this.points.push(point);},
  closePath() {},
  fill(rule) {this.fillRule=rule;paints.push(['polygon',this.fillStyle,...this.points]);},
  fillText(text) { paints.push(['label', text]); }
};
const canvas = {getContext() { return ctx; }};
const document = {querySelector(selector) {
  if (selector === '#analysis') return canvas;
  return fields[selector] ??= {textContent:'',addEventListener() {}};
}};
const browser = vm.createContext({document,performance:{now:() => now},
  Image:class {constructor() {this.naturalWidth=1000;this.naturalHeight=500;images.push(this);}},
  fetch:() => new Promise(() => {}),setTimeout:() => {},Date,console});
vm.runInContext(source,browser);
function snapshot(frame, count, final=false, status='streaming') {
  return {jpeg:'frame'+frame,result:{input_sequence:frame,input_sha256:'hash'+frame,
    source_mode:'live_camera',server_image_age_s:0,is_final:final,status,
    inference_s:1,first_box_s:1,profile:'array_four',image_max_tokens:512,
    detections:Array.from({length:count},(_,i) => ({label:i?'table':'chair',color:'#abc',
      bbox_normalized:[.1+i*.1,.2,.5+i*.1,.8]}))}};
}
browser.applySnapshot(snapshot(1,1));
browser.applySnapshot(snapshot(2,1));
assert.equal(images.length,2);
images[0].onload(); // Older JPEG finishes decoding late; it must not paint.
assert.equal(paints.length,0);
images[1].onload();
assert.equal(paints[0][1],'data:image/jpeg;base64,frame2');
assert.equal(paints.filter(p=>p[0]==='box').length,1);
browser.applySnapshot(snapshot(2,2));
assert.equal(images.length,2); // Additional boxes reuse exactly the same image.
assert.equal(paints.filter(p=>p[0]==='box').length,2);
browser.info();
assert.match(fields['#objects'].textContent,/chair, table.*Receiving more/);
assert.match(fields['#info'].textContent,/First box 1.00 s/);
now=16000;browser.info();
assert.equal(paints.filter(p=>p[0]==='box').length,0);
assert.match(fields['#objects'].textContent,/Expired analysis/);
browser.applySnapshot(snapshot(2,0,true,'invalid_response'));browser.info();
assert.equal(paints.filter(p=>p[0]==='box').length,0);
assert.match(fields['#objects'].textContent,/boxes cleared/);
browser.applySnapshot(snapshot(3,0,false,'processing'));images[2].onload();browser.info();
assert.equal(paints.filter(p=>p[0]==='box').length,0);
assert.match(fields['#objects'].textContent,/Generating first box/);
const paused=snapshot(3,1,true,'ok');paused.result.server_image_age_s=100;
Object.assign(paused.result,{inference_paused:true,scene_unchanged:true,scene_checked_age_s:0});
browser.applySnapshot(paused);browser.info();
assert.equal(paints.filter(p=>p[0]==='box').length,1);
assert.match(fields['#mode'].textContent,/paused.*unchanged/);
now+=2100;browser.info();
assert.equal(paints.filter(p=>p[0]==='box').length,0);
assert.match(fields['#objects'].textContent,/Expired analysis/);
const door=snapshot(3,1,true,'ok');door.result.detections[0].label='door';door.result.detections[0].door_state='closed';
door.result.detections[0].color='#ef4444';
browser.applySnapshot(door);browser.info();
assert.match(fields['#objects'].textContent,/Door Closed/);
assert(paints.some(p=>p[0]==='label'&&p[1]==='Door Closed'));
assert.equal(ctx.strokeStyle,'#ef4444');
door.result.detections[0].door_state='open';door.result.detections[0].color='#22c55e';browser.applySnapshot(door);browser.info();
assert.match(fields['#objects'].textContent,/Door Open/);
assert(paints.some(p=>p[0]==='label'&&p[1]==='Door Open'));
assert.equal(ctx.strokeStyle,'#22c55e');
door.result.door_layout={suppressed_count:1};browser.applySnapshot(door);browser.info();
assert.match(fields['#objects'].textContent,/1 touching\/overlapping door prediction/);
console.log('PASS: progressive boxes, image race, expiry and failure clearing');
const scene=snapshot(44,0,true,'ok');
scene.result.detections=[
 {label:'person',bbox_normalized:[0,0,.2,.5]},
 {label:'chair',bbox_normalized:[.8,.6,1,1]},
 {label:'path',bbox_normalized:[.2,.5,.8,1],polygon_normalized:[[.2,1],[.3,.7],[.5,.5],[.6,.8],[.8,1]]}
];
browser.applySnapshot(scene);images[images.length-1].onload();browser.info();
assert(paints.some(p=>p[0]==='label'&&p[1]==='Front-left / upper image'));
assert(paints.some(p=>p[0]==='label'&&p[1]==='Front-right / lower image'));
assert(paints.some(p=>p[0]==='label'&&p[1]==='Path (visual candidate)'));
assert.equal(paints.filter(p=>p[0]==='box').length,2); // Person/chair only: Path has no outline.
assert.equal(paints.filter(p=>p[0]==='shade').length,0); // Never paint the bounding rectangle.
assert.equal(paints.filter(p=>p[0]==='polygon').length,1);
assert.equal(paints.find(p=>p[0]==='polygon')[1],'rgba(165,243,252,0.22)');
assert.equal(ctx.fillRule,'evenodd');
assert(paints.findIndex(p=>p[0]==='polygon')<paints.findIndex(p=>p[0]==='box'));
assert.deepEqual(paints.find(p=>p[0]==='polygon').slice(2),[[200,500],[300,350],[500,250],[600,400],[800,500]]);
let answer=browser.answerQuestion('人和椅子在哪里?');
assert.match(answer.text,/Frame 44.*hash44/);
assert.match(answer.text,/person 1: Front-left; upper image/);
assert.match(answer.text,/chair 1: Front-right; lower image/);
assert.equal(answer.frameKey,'44:hash44');
assert.equal(answer.jpeg,'data:image/jpeg;base64,frame44');
assert.match(browser.answerQuestion('Where is the path?').text,/clearance and reachability are not verified/);
assert.match(browser.answerQuestion('Where is the door?').text,/does not prove absence/);
assert.match(browser.answerQuestion('What is behind the robot?').text,/cannot be observed/);
const original=JSON.stringify(answer);
browser.applySnapshot(snapshot(45,1,true,'ok'));
assert.match(browser.answerQuestion('chair').text,/still loading/);
images[images.length-1].onload();
assert.equal(JSON.stringify(answer),original); // Old answer retains its exact image and frame.
assert.match(browser.answerQuestion('chair').text,/Frame 45/);
now+=16000;
assert.match(browser.answerQuestion('chair').text,/No fresh valid/);
const invalid=snapshot(46,0,true,'invalid_response');browser.applySnapshot(invalid);images[images.length-1].onload();
assert.match(browser.answerQuestion('door').text,/No fresh valid/);
assert.match(browser.answerQuestion(' ').text,/Please ask/);
console.log('PASS: direction labels and same-frame class chat, missing classes, stale/loading/error rejection');
