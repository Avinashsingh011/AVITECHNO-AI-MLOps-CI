/* Local lab credentials: keep bearer token in the page's memory only. */
function setupAccess(key, onLogin) {
  let token = "";
  const slot = document.createElement("section");
  slot.hidden = true;
  slot.style.margin = "12px 0";
  slot.innerHTML = '<form><label>Username<input name="username" autocomplete="username" required maxlength="64"></label><label>Password<input name="password" type="password" autocomplete="current-password" required maxlength="128"></label><button type="submit">Sign in</button></form><p role="status"></p><button type="button" hidden>Sign out</button>';
  (key.closest("label") || key).insertAdjacentElement("afterend",slot);
  const form=slot.querySelector("form"), status=slot.querySelector("p"), logout=slot.querySelector("button[type=button]");
  fetch("/auth/mode",{cache:"no-store"}).then(r=>r.ok?r.json():null).then(j=>{
    if(j && j.mode==="rbac"){slot.hidden=false;key.disabled=true;key.value="";key.placeholder="API key disabled in RBAC mode"}
  }).catch(()=>{});
  form.addEventListener("submit",async e=>{
    e.preventDefault();
    const submit=form.querySelector("button");submit.disabled=true;
    try{
      const r=await fetch("/auth/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(Object.fromEntries(new FormData(form)))});
      if(!r.ok)throw new Error(r.status===429?"Try again later":"Sign-in failed");
      const j=await r.json();
      token=j.access_token;
      form.reset();form.hidden=true;logout.hidden=false;
      status.textContent="Signed in: "+j.username+" ("+j.role+") · expires in "+Math.round(j.expires_in/60)+" min";
      onLogin?.();
    }catch(e){status.textContent=e.message}
    finally{submit.disabled=false;form.elements.password.value=""}
  });
  logout.addEventListener("click",()=>{token="";location.reload()});
  return {headers:()=>token?{"Authorization":"Bearer "+token}:{"X-API-Key":key.value}};
}
