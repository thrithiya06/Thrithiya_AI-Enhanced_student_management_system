const fs = require('fs');

const elements = {};
function createMockElement(id, tagName = 'div') {
  return {
    id,
    tagName,
    value: '',
    textContent: '',
    innerText: '',
    innerHTML: '',
    className: '',
    classList: {
      _classes: new Set(),
      add: function(c) { this._classes.add(c); },
      remove: function(c) { this._classes.delete(c); },
      contains: function(c) { return this._classes.has(c); }
    },
    style: {},
    disabled: false,
    querySelector: () => null,
    querySelectorAll: () => []
  };
}

const mockDoc = {
  getElementById: (id) => {
    if (!elements[id]) elements[id] = createMockElement(id);
    return elements[id];
  },
  querySelector: (sel) => {
    return createMockElement('sel_' + sel);
  },
  querySelectorAll: (sel) => {
    return [];
  },
  addEventListener: () => {}
};

const mockWindow = {
  location: { origin: 'http://localhost:8000' },
  addEventListener: (event, cb) => {
    if (event === 'DOMContentLoaded') {
      setTimeout(cb, 10);
    }
  }
};

const mockSessionStorage = {
  _data: {},
  getItem: function(k) { return this._data[k] || null; },
  setItem: function(k, v) { this._data[k] = String(v); },
  removeItem: function(k) { delete this._data[k]; }
};

global.window = mockWindow;
global.document = mockDoc;
global.sessionStorage = mockSessionStorage;
global.fetch = async (url, opts) => {
  throw new Error('Connection refused (mock)');
};

const appJsCode = fs.readFileSync('Frontend/app.js', 'utf8');
eval(appJsCode);

async function testLogin() {
  console.log('Testing Admin login...');
  mockDoc.getElementById('loginIdentifier').value = 'admin';
  mockDoc.getElementById('loginPassword').value = 'admin123';
  await handleUnifiedLogin({ preventDefault: () => {} });
  console.log('Admin login finished!');
  console.log('currentUser:', currentUser);
  console.log('authScreen hidden:', mockDoc.getElementById('authScreen').classList.contains('hidden'));
  console.log('appDashboard hidden:', mockDoc.getElementById('appDashboard').classList.contains('hidden'));

  console.log('\nTesting Student login...');
  mockDoc.getElementById('loginIdentifier').value = 'aarav';
  mockDoc.getElementById('loginPassword').value = 'student123';
  await handleUnifiedLogin({ preventDefault: () => {} });
  console.log('Student login finished!');
  console.log('currentUser:', currentUser);

  console.log('\nTesting Faculty login...');
  mockDoc.getElementById('loginIdentifier').value = 'karthik';
  mockDoc.getElementById('loginPassword').value = 'teacher123';
  await handleUnifiedLogin({ preventDefault: () => {} });
  console.log('Faculty login finished!');
  console.log('currentUser:', currentUser);
}

testLogin().catch(e => console.error('Error during testLogin:', e));
