// Node only. Exercise the inline script without browser automation or CUDA.
const assert = require("node:assert/strict");
const html = require("node:fs").readFileSync(__dirname + "/../doc/layout.html", "utf8");
const vm = require("node:vm");

class Element {
    constructor(value = "") {
        this.value = value;
        this.style = {};
        this.children = [];
        this.handlers = {};
    }
    append(...items) { this.children.push(...items); }
    replaceChildren() { this.children = []; }
    addEventListener(name, fn) { (this.handlers[name] ??= []).push(fn); }
    send(name) { for (const fn of this.handlers[name]) fn(); }
}
const ids = new Map();
for (const [,tag,id,attrs] of html.matchAll(/<(\w+)\b[^>]*\bid="([^"]+)"([^>]*)>/g)) {
    assert.ok(!ids.has(id), id);
    ids.set(id, new Element(attrs.match(/value="([^"]+)"/)?.[1]));
}
const controls = [...html.matchAll(/<(?:input|select) [^>]*id="(\w+)"/g)].map(m => ids.get(m[1]));
for (const [,id,options] of html.matchAll(/<select id="(\w+)">(.*?)<\/select>/gs)) {
    const opts = [...options.matchAll(/<option([^>]*)>([^<]+)/g)];
    ids.get(id).value = (opts.find(m => m[1].includes("selected")) || opts[0])[2];
}
const el = id => { assert.ok(ids.has(id), id); return ids.get(id); };
const context = {document:{
    getElementById:el, createElement:() => new Element(),
    querySelectorAll:sel => sel==="select,input" ? controls : []
}};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
for (const [key,cols,count] of [["a",16,256],["b",8,128],["c",8,128]]) {
    const entries = new Set();
    for (let l=0;l<32;l++) {
        for (const [r,c] of context.atom(l)[key]) {
            entries.add(r*cols+c);
            if (key==="a") entries.add(r*cols+c+1);
            if (key==="b") entries.add((r+1)*cols+c);
        }
    }
    assert.equal(entries.size,count);
    for(let i=0;i<count;i++) assert.ok(entries.has(i));
}
for(let v=0;v<16;v++) {
    const banks=Array.from({length:8},(_,i) => context.firstBank(i,v,true));
    assert.equal(new Set(banks).size,8);
}
for (const [tag,id] of [["v0",1],["v1",4],["v2",5]]) {
    assert.equal(context.splitFor(tag,10119).id,id);
    for(let i=0;i<131072;) {
        const s=context.splitFor(tag,i);
        assert.equal(s.begin,i);
        assert.ok(s.end>i && s.end<=131072);
        assert.equal(context.splitFor(tag,s.end-1).id,s.id);
        i=s.end;
    }
}
el("lane2").value=6;
el("lane2").send("input");
assert.equal(+el("lane").value,6);
assert.match(el("peerRead").textContent,/读取 lane 2 /);
el("col").value=19;
el("col").send("input");
assert.match(el("rotval").textContent,/配对列 51 来自 lane 6/);
el("stepK").value=7;
el("stepK").send("input");
assert.match(el("liveRead").textContent,/共 2 字/);
console.log("PASS  layout.html · MMA A/B/C coverage, bank permutation, split boundaries and controls");
