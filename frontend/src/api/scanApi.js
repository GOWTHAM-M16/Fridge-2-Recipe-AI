import { apiClient } from './client'

export async function uploadFridgeScan(fileOrBlob, filename = 'fridge_capture.jpg') {
  const formData = new FormData()
  formData.append('file', fileOrBlob, filename)

  const response = await apiClient.post('/scans', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    timeout: 60000,
  })
  return response.data
}

export async function fetchScanDetail(scanId) {
  const response = await apiClient.get(`/scans/${scanId}`)
  return response.data
}

export async function fetchScanImageBlobUrl(scanId) {
  const response = await apiClient.get(`/scans/${scanId}/image`, {
    responseType: 'blob',
  })
  return URL.createObjectURL(response.data)
}

export async function cropDetectRegion(scanId, payload) {
  const response = await apiClient.post(`/scans/${scanId}/crop-detect`, payload, {
    timeout: 60000,
  })
  return response.data
}

export async function addScanIngredient(scanId, payload) {
  const response = await apiClient.post(`/scans/${scanId}/ingredients`, payload)
  return response.data
}

export async function updateScanIngredient(scanId, ingredientId, payload) {
  const response = await apiClient.patch(
    `/scans/${scanId}/ingredients/${ingredientId}`,
    payload
  )
  return response.data
}

export async function deleteScanIngredient(scanId, ingredientId) {
  const response = await apiClient.delete(
    `/scans/${scanId}/ingredients/${ingredientId}`
  )
  return response.data
}

export async function rescanScanImage(scanId) {
  const response = await apiClient.post(
    `/scans/${scanId}/rescan`,
    {},
    { timeout: 60000 }
  )
  return response.data
}

export async function verifyUncertainScanItems(scanId) {
  const response = await apiClient.post(
    `/scans/${scanId}/verify-uncertain`,
    {},
    { timeout: 120000 }
  )
  return response.data
}
