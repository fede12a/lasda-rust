use crate::{ocr::Provider, profile::Profiles};
use anyhow::{Result, ensure};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};
use zeroize::Zeroizing;

pub struct ProtectedKey(Vec<u8>);

impl ProtectedKey {
    pub fn path(provider: Provider) -> Result<PathBuf> {
        Ok(Profiles::path()?.with_file_name(match provider {
            Provider::Gemini => "gemini.dpapi",
            Provider::Zai => "zai.dpapi",
        }))
    }

    pub fn load(path: &Path, provider: Provider) -> Result<Option<Self>> {
        match fs::read(path) {
            Ok(blob) => {
                let protected = Self(blob);
                protected.reveal(provider)?;
                Ok(Some(protected))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn save(path: &Path, provider: Provider, key: &str) -> Result<Self> {
        Self::save_scoped(path, scope(provider), key)
    }

    fn save_scoped(path: &Path, scope: &[u8], key: &str) -> Result<Self> {
        let key = key.trim();
        ensure!(
            valid_key(key),
            "Enter a nonempty API key without spaces or control characters."
        );
        let protected = Self(dpapi::protect(key.as_bytes(), scope)?);
        let dir = path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Invalid key store path"))?;
        fs::create_dir_all(dir)?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(&protected.0)?;
        file.as_file().sync_all()?;
        file.persist(path).map_err(|error| error.error)?;
        Ok(protected)
    }

    pub fn remove(path: &Path) -> Result<()> {
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub fn reveal(&self, provider: Provider) -> Result<Zeroizing<String>> {
        let key = dpapi::unprotect(&self.0, scope(provider))?;
        ensure!(valid_key(&key), "Invalid protected API key.");
        Ok(key)
    }
}

pub struct CloudflareToken;

impl CloudflareToken {
    const SCOPE: &[u8] = b"LasdaCleanerRust/CloudflareWorkersAI/v1";

    pub fn path() -> Result<PathBuf> {
        Ok(Profiles::path()?.with_file_name("cloudflare-workers-ai.dpapi"))
    }

    pub fn save(token: &str) -> Result<()> {
        ProtectedKey::save_scoped(&Self::path()?, Self::SCOPE, token)?;
        Ok(())
    }

    pub fn load() -> Result<Option<Zeroizing<String>>> {
        match fs::read(Self::path()?) {
            Ok(blob) => {
                let token = dpapi::unprotect(&blob, Self::SCOPE)?;
                ensure!(valid_key(&token), "Invalid protected Cloudflare token");
                Ok(Some(token))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.len() <= 4096 && key.bytes().all(|byte| byte.is_ascii_graphic())
}

fn scope(provider: Provider) -> &'static [u8] {
    match provider {
        Provider::Gemini => b"LasdaCleanerRust/Gemini/v1",
        Provider::Zai => b"LasdaCleanerRust/Zai/v1",
    }
}

#[cfg(windows)]
mod dpapi {
    use anyhow::{Result, ensure};
    use std::{io, ptr, slice};
    use windows_sys::Win32::{
        Foundation::LocalFree,
        Security::Cryptography::{
            CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData,
        },
    };
    use zeroize::{Zeroize, Zeroizing};

    // DPAPI treats input blobs as read-only, despite the mutable member type.
    fn input(bytes: &[u8]) -> Result<CRYPT_INTEGER_BLOB> {
        Ok(CRYPT_INTEGER_BLOB {
            cbData: bytes.len().try_into()?,
            pbData: bytes.as_ptr().cast_mut(),
        })
    }

    #[derive(Default)]
    struct Output(CRYPT_INTEGER_BLOB);

    impl Output {
        fn bytes(&self) -> Result<&[u8]> {
            ensure!(
                self.0.cbData > 0 && !self.0.pbData.is_null(),
                "Windows returned an empty key blob."
            );
            // SAFETY: On success DPAPI allocates cbData initialized bytes for this blob.
            Ok(unsafe { slice::from_raw_parts(self.0.pbData, self.0.cbData as usize) })
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            if !self.0.pbData.is_null() {
                // SAFETY: The buffer belongs to this output and DPAPI requires LocalFree.
                unsafe {
                    LocalFree(self.0.pbData.cast());
                }
            }
        }
    }

    pub fn protect(key: &[u8], entropy: &[u8]) -> Result<Vec<u8>> {
        let (key, entropy) = (input(key)?, input(entropy)?);
        let mut out = Output::default();
        // SAFETY: The blobs and their backing buffers live through the call.
        let ok = unsafe {
            CryptProtectData(
                &key,
                ptr::null(),
                &entropy,
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out.0,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(out.bytes()?.to_vec())
    }

    pub fn unprotect(ciphertext: &[u8], entropy: &[u8]) -> Result<Zeroizing<String>> {
        let (ciphertext, entropy) = (input(ciphertext)?, input(entropy)?);
        let mut out = Output::default();
        // SAFETY: The blobs and their backing buffers live through the call.
        let ok = unsafe {
            CryptUnprotectData(
                &ciphertext,
                ptr::null_mut(),
                &entropy,
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out.0,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error().into());
        }
        // Do not include decrypted bytes in errors.
        let result = std::str::from_utf8(out.bytes()?)
            .map(|key| Zeroizing::new(key.to_owned()))
            .map_err(|_| anyhow::anyhow!("Invalid protected API key encoding."));
        // SAFETY: The call succeeded and bytes() verified the returned buffer.
        unsafe {
            slice::from_raw_parts_mut(out.0.pbData, out.0.cbData as usize).zeroize();
        }
        result
    }
}

#[cfg(not(windows))]
mod dpapi {
    pub fn protect(_: &[u8], _: &[u8]) -> anyhow::Result<Vec<u8>> {
        anyhow::bail!("Encrypted API key storage requires Windows.")
    }
    pub fn unprotect(_: &[u8], _: &[u8]) -> anyhow::Result<zeroize::Zeroizing<String>> {
        anyhow::bail!("Encrypted API key storage requires Windows.")
    }
}
