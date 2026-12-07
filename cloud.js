// Аккаунты и общая база жестов: Firebase Auth + Firestore.
// Firebase подгружается лениво: без интернета сайт работает в гостевом режиме.
import { firebaseConfig } from './firebase-config.js';

const V = '10.12.2';
const BASE = `https://www.gstatic.com/firebasejs/${V}`;
let A, F, auth, db;

export async function init(onUser) {
  const [{ initializeApp }, authMod, fsMod] = await Promise.all([
    import(`${BASE}/firebase-app.js`),
    import(`${BASE}/firebase-auth.js`),
    import(`${BASE}/firebase-firestore.js`),
  ]);
  A = authMod; F = fsMod;
  const app = initializeApp(firebaseConfig);
  auth = A.getAuth(app);
  try {
    db = F.initializeFirestore(app, { localCache: F.persistentLocalCache({ tabManager: F.persistentMultipleTabManager() }) });
  } catch {
    db = F.getFirestore(app);
  }
  A.onAuthStateChanged(auth, onUser);
  A.getRedirectResult(auth).catch(() => {});
}

export const ready = () => !!auth;
export const setLang = (l) => { if (auth) auth.languageCode = l; };

export async function signInGoogle() {
  const provider = new A.GoogleAuthProvider();
  try {
    await A.signInWithPopup(auth, provider);
  } catch (e) {
    if (['auth/popup-blocked', 'auth/operation-not-supported-in-this-environment', 'auth/cancelled-popup-request'].includes(e.code)) {
      await A.signInWithRedirect(auth, provider);
      return;
    }
    throw e;
  }
}
export const signInEmail = (email, pass) => A.signInWithEmailAndPassword(auth, email, pass);
export async function signUpEmail(name, email, pass) {
  const cred = await A.createUserWithEmailAndPassword(auth, email, pass);
  if (name) await A.updateProfile(cred.user, { displayName: name });
  return cred;
}
export const resetPassword = (email) => A.sendPasswordResetEmail(auth, email);
export const signOut = () => A.signOut(auth);

// Образцы храним строкой: "x,y,z,...;x,y,z,..." (Firestore не умеет массивы в массивах)
const pack = (feats) => feats.map((f) => f.map((v) => Math.round(v * 100) / 100).join(',')).join(';');
const unpack = (s) => (s || '').split(';').map((r) => r.split(',').map(Number)).filter((a) => (a.length === 63 || a.length === 129) && a.every(Number.isFinite));
const toItem = (d) => ({ id: d.id, uid: d.get('uid'), label: d.get('label'), feats: unpack(d.get('data')) });

// Одна запись = один документ. id создаётся сразу, поэтому работает и без сети (отправится позже).
export function addSample(uid, label, feats) {
  const ref = F.doc(F.collection(db, 'samples'));
  F.setDoc(ref, { uid, label, n: feats.length, data: pack(feats), createdAt: F.serverTimestamp() })
    .catch((e) => console.error('addSample', e));
  return ref.id;
}

export async function loadMine(uid) {
  const snap = await F.getDocs(F.query(F.collection(db, 'samples'), F.where('uid', '==', uid)));
  return snap.docs.map(toItem);
}

export async function loadShared(max = 600) {
  const snap = await F.getDocs(F.query(F.collection(db, 'samples'), F.orderBy('createdAt', 'desc'), F.limit(max)));
  return snap.docs.map(toItem);
}

export async function deleteSamples(ids) {
  await Promise.all(ids.map((id) => F.deleteDoc(F.doc(db, 'samples', id))));
}
