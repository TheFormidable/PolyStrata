/** Intel Mac with XNU-NVG: the NVIDIA card is a CUDA device, not a Metal one. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {chmodSync,mkdtempSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {delimiter,join} from 'node:path';

test('an NVIDIA card on an x86_64 Mac is reported as CUDA', {skip:process.platform==='win32'}, async()=>{
  const bin=mkdtempSync(join(tmpdir(),'intel-mac-'));
  const tool=join(bin,'system_profiler');
  writeFileSync(tool,`#!/bin/sh\necho '{"SPDisplaysDataType":[{"sppci_model":"NVIDIA GeForce RTX 5050","spdisplays_vram":"8 GB"}]}'\n`);
  chmodSync(tool,0o755);
  const saved={platform:process.platform,arch:process.arch,path:process.env.PATH};
  process.env.PATH=bin+delimiter+saved.path;
  Object.defineProperty(process,'platform',{value:'darwin',configurable:true});
  Object.defineProperty(process,'arch',{value:'x64',configurable:true});
  try{
    const {detect}=await import('../server/hardware.mjs');
    const h=await detect({force:true});
    assert.deepEqual(h.gpus.map(g=>[g.id,g.vendor,g.backend,g.vramGb]),[['cuda:0','nvidia','cuda',8]]);
    assert.equal(h.accelerator.backend,'cuda');
    const smi=join(bin,'nvidia-smi');
    writeFileSync(smi,`#!/bin/sh\necho '0, GPU-1, 00000000:01:00.0, NVIDIA GeForce RTX 5050, 8151, 620.85.02'\n`);
    chmodSync(smi,0o755);
    const again=await detect({force:true});
    assert.equal(again.gpus.length,1,'the card is listed once');
    assert.equal(again.accelerator.backend,'cuda');
  }finally{
    process.env.PATH=saved.path;
    Object.defineProperty(process,'platform',{value:saved.platform,configurable:true});
    Object.defineProperty(process,'arch',{value:saved.arch,configurable:true});
  }
});
